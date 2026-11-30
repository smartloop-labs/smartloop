//! Port of `smartloop/api/main.py`.
//!
//! The axum application with lifespan management (startup/shutdown), the
//! `/health`, `/agents` and `/` endpoints, and the server entry points.

use std::net::SocketAddr;
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{ConnectInfo, Request};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::get;
use axum::Router;
use once_cell::sync::Lazy;
use parking_lot::{Mutex, RwLock};
use regex::Regex;
use serde_json::{json, Map, Value};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

use crate::api::config::{api_settings, API_SETTINGS};
use crate::api::middleware::ProjectScopeMiddleware;
use crate::api::routers;
use crate::api::services::{get_api_client, get_model_service, ModelService};
use crate::config::AppSettings;
use crate::llms::base_llm::BaseLLM;
use crate::llms::llama_cpp::LlamaCpp;
use crate::model::downloader::artifact_downloader::SLPArtifactDownloader;
use crate::platform::release_agent::run_release_poll_loop;
use crate::platform::token_agent::run_token_refresh_loop;
use crate::supervisor::routing::{with_project_routing, AgentPool, PoolProvider};
use crate::supervisor::service::{
    get_pool, get_supervisor, start_supervisor, stop_supervisor, supervision_enabled, Supervisor,
};
use crate::utils::log_utils::print_logo;
use crate::utils::logging_setup::{
    get_logger, make_log_queue, setup_root_logging, shutdown_logging, start_listener, ListenerOptions,
    QueueListener,
};
use crate::workspace::context::{owns_workspace, pinned_project_id};
use crate::workspace::migrations::{adopt_confined_home, migrate_project_state, split_project_state};
use crate::workspace::workspace::SharedWorkspace;
use crate::workspace::{DocumentStatus, Workspace};
pub struct LogTarget;

impl LogTarget {
    pub const ACCESS: &str = "smartloop.api.access";
    pub const SERVER: &str = "smartloop.api.server";
    pub const MAIN: &str = "smartloop.api.main";
}

/// App title / description / version (the FastAPI metadata).  The OpenAPI
/// document and Swagger UI live in [`crate::api::openapi`].
pub const APP_TITLE: &str = "Smartloop";
pub const APP_DESCRIPTION: &str = "Smartloop local LLM inference framework - OpenAI-compatible API server";

/// Module-level `AppSettings` with `version` set to the crate version.
pub static APP_SETTINGS: Lazy<RwLock<AppSettings>> = Lazy::new(|| {
    let mut settings = AppSettings::new();
    settings.version = Some(crate::VERSION.to_string());
    RwLock::new(settings)
});

/// Port file for persisting the actual bound port (shared in home directory):
/// `<home_dir>/server.port`.
pub static PORT_FILE: Lazy<String> = Lazy::new(|| {
    PathBuf::from(APP_SETTINGS.read().home_dir())
        .join("server.port")
        .to_string_lossy()
        .into_owned()
});

/// Matches tokens in access-log lines so they can be redacted.
pub const TOKEN_RE: &str = r"(access_token|refresh_token)=[^&\s]+";

static TOKEN_REGEX: Lazy<Regex> = Lazy::new(|| Regex::new(TOKEN_RE).expect("valid regex"));

/// Redact `access_token=` / `refresh_token=` values from an access-log line
/// (`_TokenRedactFilter`), replacing them with `<redacted>`.
pub fn redact_tokens(line: &str) -> String {
    TOKEN_REGEX.replace_all(line, "${1}=<redacted>").into_owned()
}

/// GGUF `general.file_type` numeric code → human-readable quantization label.
pub const GGUF_FTYPE_MAP: &[(&str, &str)] = &[
    ("0", "F32"), ("1", "F16"), ("2", "Q4_0"), ("3", "Q4_1"),
    ("7", "Q8_0"), ("8", "Q5_0"), ("9", "Q5_1"), ("10", "Q2_K"),
    ("11", "Q3_K_S"), ("12", "Q3_K_M"), ("13", "Q3_K_L"),
    ("14", "Q4_K_S"), ("15", "Q4_K_M"), ("16", "Q5_K_S"),
    ("17", "Q5_K_M"), ("18", "Q6_K"), ("19", "IQ2_XXS"),
    ("20", "IQ2_XS"), ("21", "IQ3_XXS"), ("22", "IQ1_S"),
    ("23", "IQ4_NL"), ("24", "IQ3_S"), ("25", "IQ2_S"),
    ("26", "IQ4_XS"), ("27", "IQ1_M"), ("28", "BF16"),
];

/// Quantization hint in a GGUF file name (e.g. `Q4_K_M`), case-insensitive.
static QUANT_IN_NAME: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)[_\-\.]((?:I?Q\d[_A-Z\d]*|F16|F32|BF16))").expect("valid regex"));

/// Python's `str(bool)`, for log lines that printed one.
fn py_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// The message of a caught panic payload.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// Run a best-effort step, turning a panic into an error message (the
/// Python wrapped these in `try/except Exception`).
fn best_effort<R>(f: impl FnOnce() -> R) -> Result<R, String> {
    std::panic::catch_unwind(AssertUnwindSafe(f)).map_err(|p| panic_message(p.as_ref()))
}

/// Run blocking work on the blocking pool, mapping a panic to an error.
async fn blocking<R, F>(f: F) -> Result<R, String>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(value) => Ok(value),
        Err(e) if e.is_panic() => Err(panic_message(e.into_panic().as_ref())),
        Err(e) => Err(e.to_string()),
    }
}

/// Check whether `llm` is a `LlamaCpp` instance.
fn is_llama_cpp_instance(llm: &dyn BaseLLM) -> bool {
    llm.as_any().downcast_ref::<LlamaCpp>().is_some()
}

/// Return the expected GGUF model file path from the config, or `None`.
pub fn get_model_file_path() -> Option<String> {
    if !Path::new(&Workspace::config_file()).exists() {
        return None;
    }
    let workspace = Workspace::load()?;
    let active_model = workspace.models.iter().find(|m| m.is_active)?;
    Some(
        Path::new(&workspace.models_dir)
            .join(&active_model.model_id)
            .join(format!("{}.gguf", active_model.model_id))
            .to_string_lossy()
            .into_owned(),
    )
}

/// Background task: poll for config and model file, then load the model.
pub async fn wait_for_config_and_load(model_service: Arc<ModelService>) {
    tracing::info!(target: LogTarget::ACCESS, "Waiting for config and model file to be ready...");
    loop {
        if !Path::new(&Workspace::config_file()).exists() {
            tokio::time::sleep(Duration::from_secs(2)).await;
            continue;
        }
        if let Some(model_file) = get_model_file_path()
            && Path::new(&model_file).exists()
        {
            break;
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    tracing::info!(target: LogTarget::MAIN, "Config and model file detected! Loading model...");
    match blocking(move || model_service.load_model()).await {
        Ok(Ok(_)) => tracing::info!(target: LogTarget::MAIN, "Model loaded successfully."),
        Ok(Err(e)) => tracing::error!(target: LogTarget::MAIN, "Failed to load model: {}", e),
        Err(e) => tracing::error!(target: LogTarget::MAIN, "Failed to load model: {}", e),
    }
}

/// Failure of [`bootstrap_orchestrator_model`].
#[derive(Debug, thiserror::Error)]
pub enum BootstrapError {
    /// `FileNotFoundError` in Python: the model is missing and this process
    /// does not own the workspace.
    #[error("{0}")]
    FileNotFound(String),
    /// `RuntimeError`: e.g. no bootstrap models available.
    #[error("{0}")]
    Runtime(String),
    /// Any other failure (download, workspace save, ...).
    #[error(transparent)]
    Other(#[from] anyhow::Error),
}

/// What the bootstrap needs from a downloader (seam for tests; implemented
/// by [`SLPArtifactDownloader`]).
pub trait OrchestratorDownloader: Send + Sync {
    /// The models offered by the unauthenticated bootstrap source.
    fn list_bootstrap_models(&self) -> anyhow::Result<Vec<Value>>;
    /// Download `model_name`'s artifacts via the bootstrap source.
    fn bootstrap_download(&self, model_name: &str) -> anyhow::Result<PathBuf>;
}

impl OrchestratorDownloader for SLPArtifactDownloader {
    fn list_bootstrap_models(&self) -> anyhow::Result<Vec<Value>> {
        self.bootstrap_source().list_models()
    }

    fn bootstrap_download(&self, model_name: &str) -> anyhow::Result<PathBuf> {
        SLPArtifactDownloader::bootstrap_download(self, Some(model_name), None).map_err(anyhow::Error::from)
    }
}

/// Download the orchestrator base model via the unauthenticated bootstrap
/// source and register it in the workspace.
///
/// Used as a fallback when the orchestrator GGUF is missing on disk (e.g. a
/// workspace created before the model was bootstrapped). Mirrors the core of
/// the `POST /v1/bootstrap` endpoint without the SSE streaming.
///
/// Workspace-owner work, like the token refresh and release polling: the
/// weights live in one shared `models_dir` and the record of them lives in
/// `config.json`, which a per-project agent never writes.  A child that ran
/// this would download a copy of the weights per project and then lose the
/// `downloaded` flag at save, so the next start would do it again.  Children
/// normally never reach here because the pool sets `SLP_API_PRELOAD_MODEL=0`
/// — but only when there is a model host to reach, so with the host disabled
/// or failed they inherit the supervisor's preload setting and do arrive.
pub fn bootstrap_orchestrator_model(model_service: &ModelService) -> Result<(), BootstrapError> {
    bootstrap_orchestrator_model_with(
        || model_service.ensure_workspace(None),
        |workspace| {
            Box::new(SLPArtifactDownloader::new(workspace.clone(), Arc::new(get_logger(LogTarget::MAIN)), None))
                as Box<dyn OrchestratorDownloader>
        },
    )
}

/// [`bootstrap_orchestrator_model`] with injectable workspace and downloader.
///
/// `ensure_workspace` stands in for `model_service._ensure_workspace()` and
/// `make_downloader` for `SLPArtifactDownloader(workspace, logger)`; neither is
/// called when this process does not own the workspace.
pub fn bootstrap_orchestrator_model_with<W, D>(
    ensure_workspace: W,
    make_downloader: D,
) -> Result<(), BootstrapError>
where
    W: FnOnce() -> anyhow::Result<SharedWorkspace>,
    D: FnOnce(&SharedWorkspace) -> Box<dyn OrchestratorDownloader>,
{
    if let Some(pinned) = pinned_project_id() {
        tracing::warn!(
            target: LogTarget::MAIN,
            "[bootstrap] orchestrator model is missing, but this process serves only project {}; \
             leaving the download to the workspace owner",
            pinned
        );
        return Err(BootstrapError::FileNotFound(
            "orchestrator model is not downloaded and this process does not own the workspace".to_string(),
        ));
    }

    let workspace = ensure_workspace()?;
    let downloader = make_downloader(&workspace);
    let bootstrap_models = downloader.list_bootstrap_models()?;
    let Some(target) = bootstrap_models.first() else {
        return Err(BootstrapError::Runtime(
            "No bootstrap models available from the bootstrap source".to_string(),
        ));
    };

    let name = target.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
    let model_id = SLPArtifactDownloader::resolve_model_id(&name);

    tracing::info!(target: LogTarget::MAIN, "Bootstrapping orchestrator model '{}'...", name);
    downloader.bootstrap_download(&name)?;

    // Register (or reuse) the workspace entry and mark it downloaded so the
    // subsequent load_model() and config watchers find it. add_model is
    // alias-aware, so an existing legacy-named entry is reused, not duplicated.
    {
        let mut ws = workspace.write();
        ws.add_model(&name, &model_id, None, true);
        let models_dir = ws.models_dir.clone();
        if let Some(ws_model) = ws.get_model_mut(Some(&name)) {
            ws_model.models_dir = models_dir;
            ws_model.downloaded = true;
        }
        ws.save().map_err(anyhow::Error::from)?;
    }
    tracing::info!(target: LogTarget::MAIN, "Orchestrator model '{}' bootstrapped successfully", name);
    Ok(())
}

/// True when `err` is (or wraps) a "file not found" — Python's
/// `FileNotFoundError`, which `load_model` raises when the orchestrator GGUF
/// is not on disk yet.
fn is_file_not_found(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        cause.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound)
            || matches!(cause.downcast_ref::<BootstrapError>(), Some(BootstrapError::FileNotFound(_)))
    })
}

/// Background tasks and state held between lifespan startup and shutdown.
#[derive(Default)]
pub struct LifespanState {
    pub token_refresh_task: Option<JoinHandle<()>>,
    pub release_poll_task: Option<JoinHandle<()>>,
    pub config_watcher_task: Option<JoinHandle<()>>,
}

/// Lifespan startup: adopt a sandboxed home, load the workspace, start the
/// supervisor when enabled, run migrations, start the workspace-owner loops,
/// pre-load the model (bootstrapping it if missing) and set up the task queue.
pub async fn lifespan_startup() -> LifespanState {
    let settings = api_settings();
    tracing::info!(target: LogTarget::MAIN, "Starting Smartloop API server...");
    tracing::info!(target: LogTarget::MAIN, "Debug mode setting: {}", py_bool(settings.debug_mode));

    let home_dir = settings.home_dir();
    let api_port = settings.api_port;
    let workspace = blocking(move || {
        // The framework home is ~/.smartloop in every build, so the app and
        // the CLI share one workspace.  A build that shipped before the home
        // was resolved past the sandbox left its state under the rewritten
        // $HOME — inside the App Sandbox container, or under
        // ~/snap/smartloop/<rev> — so bring that forward before anything
        // reads the home.  Best-effort: a sandbox that denies the real home
        // leaves the install running where it already is, which is worse
        // than the move but better than not starting.
        if let Err(e) = best_effort(|| adopt_confined_home(&home_dir)) {
            tracing::error!(target: LogTarget::MAIN, "Adopting the sandboxed home failed; continuing startup: {}", e);
        }

        let mut workspace = Workspace::load();

        // When supervising, this process owns the port, the workspace record
        // and the model host — and spawns a child per project rather than
        // serving projects itself.  Off unless SLP_SUPERVISOR says otherwise,
        // so an existing install is the single server it has always been.
        if supervision_enabled()
            && let Err(e) = best_effort(|| start_supervisor(api_port, None))
        {
            tracing::error!(target: LogTarget::MAIN, "Supervisor failed to start; serving projects in-process: {}", e);
        }

        // Skills/documents moved from the user-space folder into project_dir
        // so they follow the framework's home (SLP_HOME, else ~/.smartloop).
        // Fold in anything left at the old location.  Best-effort: the old
        // path may be unreadable under the sandbox, which is precisely the
        // case this migration exists for, so it must never block startup.
        if let Err(e) = best_effort(|| migrate_project_state(workspace.as_ref())) {
            tracing::error!(target: LogTarget::MAIN, "Project state migration failed; continuing startup: {}", e);
        }

        // Break the single config.json into a workspace record plus one
        // project.json per project, so a project's state is only ever written
        // by whoever owns that project.  Idempotent, and the pre-split file is
        // kept — see split_project_state for the rollback.  Best-effort for
        // the same reason as above: a workspace that cannot be split still
        // runs.
        if let Err(e) = best_effort(|| split_project_state(workspace.as_mut())) {
            tracing::error!(target: LogTarget::MAIN, "Project state split failed; continuing startup: {}", e);
        }
        workspace
    })
    .await
    .unwrap_or_else(|e| {
        tracing::error!(target: LogTarget::MAIN, "Loading the workspace failed: {}", e);
        None
    });

    if settings.debug_mode {
        tracing::info!(target: LogTarget::MAIN, "🔧 Debug mode enabled - will load base model with LoRA adapters");
    }

    // Credentials and releases are workspace-level, and belong to whoever
    // owns the workspace.  A per-project agent skips them: N children polling
    // the same release endpoint and refreshing the same token is N times the
    // work for one answer.  Whoever owns the workspace does it once.
    //
    // This gate is about the duplicated work, not about safety.  The race it
    // used to also describe — children writing the credential store
    // underneath each other — is closed at the redemption itself, which a
    // pinned process declines outright; see refresh_access_token_now.
    let workspace_owner = owns_workspace();
    let mut state = LifespanState {
        token_refresh_task: workspace_owner.then(|| tokio::spawn(run_token_refresh_loop())),
        release_poll_task: workspace_owner.then(|| tokio::spawn(run_release_poll_loop())),
        config_watcher_task: None,
    };

    let model_service = get_model_service();

    if workspace.is_some() && !settings.preload_model {
        // Declared since the API server was written and never consulted.  It
        // earns its keep now: a per-project agent that reaches the device
        // through a model host has no reason to load weights of its own, and
        // bringing one up should not wait on (or trigger) a download.
        tracing::info!(target: LogTarget::MAIN, "Model pre-load disabled (slp_api_preload_model=0)");
    } else if workspace.is_some() {
        tracing::info!(target: LogTarget::MAIN, "Pre-loading model for current project...");
        let service = Arc::clone(&model_service);
        let outcome = blocking(move || match service.load_model() {
            Ok(_) => {
                tracing::info!(target: LogTarget::MAIN, "Model pre-loaded successfully");
            }
            Err(e) if is_file_not_found(&e) => {
                // The orchestrator base model GGUF isn't on disk yet. Pull it
                // via the unauthenticated bootstrap source and retry, rather
                // than leaving the server running with no model loaded.
                tracing::warn!(
                    target: LogTarget::MAIN,
                    "Orchestrator model missing ({}); attempting bootstrap download...",
                    e
                );
                let retried = bootstrap_orchestrator_model(&service)
                    .map_err(anyhow::Error::from)
                    .and_then(|()| service.load_model().map(|_| ()));
                match retried {
                    Ok(()) => tracing::info!(target: LogTarget::MAIN, "Model pre-loaded successfully after bootstrap"),
                    Err(e2) => tracing::error!(target: LogTarget::MAIN, "Failed to bootstrap and pre-load model: {}", e2),
                }
            }
            Err(e) => {
                tracing::error!(target: LogTarget::MAIN, "Failed to pre-load model: {}", e);
            }
        })
        .await;
        if let Err(e) = outcome {
            tracing::error!(target: LogTarget::MAIN, "Failed to pre-load model: {}", e);
        }
    } else {
        state.config_watcher_task = Some(tokio::spawn(wait_for_config_and_load(Arc::clone(&model_service))));
    }

    // Set up tasks (indexer, build, train) — the downloader task is
    // registered lazily when /v1/init is called.
    if let Some(workspace) = workspace {
        let service = Arc::clone(&model_service);
        let shared: SharedWorkspace = Arc::new(RwLock::new(workspace));
        match blocking(move || service.setup_tasks(Some(shared))).await {
            Ok(Ok(())) => tracing::info!(target: LogTarget::MAIN, "Task queue initialized"),
            Ok(Err(e)) => tracing::warn!(target: LogTarget::MAIN, "Could not initialize agents: {}", e),
            Err(e) => tracing::warn!(target: LogTarget::MAIN, "Could not initialize agents: {}", e),
        }
    }

    state
}

/// Lifespan shutdown: cancel background loops, stop the supervisor, shut down
/// tasks, unload the model and finally tear down centralized logging.
pub async fn lifespan_shutdown(state: LifespanState) {
    for task in [state.token_refresh_task, state.release_poll_task].into_iter().flatten() {
        task.abort();
    }
    if let Some(task) = state.config_watcher_task
        && !task.is_finished()
    {
        task.abort();
    }

    tracing::info!(target: LogTarget::MAIN, "Shutting down Smartloop API server...");

    // Children first: they are using the model host this also stops.
    if let Err(e) = blocking(stop_supervisor).await {
        tracing::error!(target: LogTarget::MAIN, "Supervisor shutdown failed; continuing: {}", e);
    }

    let model_service = get_model_service();
    if let Err(e) = blocking(move || {
        model_service.shutdown_tasks();
        model_service.unload_model();
    })
    .await
    {
        tracing::error!(target: LogTarget::MAIN, "Shutdown failed: {}", e);
    }

    tracing::info!(target: LogTarget::MAIN, "Model unloaded, shutdown complete");

    // Tear down centralized logging last so the lines above still flush
    // through the rotating file handler.
    let listener = LOG_LISTENER.lock().take();
    shutdown_logging(listener.as_ref());
}

// ------------------------------------------------------------------ Request guard

/// Every method Starlette's CORS middleware expands `allow_methods=["*"]` to.
const CORS_ALL_METHODS: &str = "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT";
/// `Access-Control-Max-Age` (Starlette's default, 600 s).
const CORS_MAX_AGE: &str = "600";
/// Names of this machine's loopback, which a request's `Host` and a local
/// page's origin may give.
const LOOPBACK_HOSTS: [&str; 4] = ["localhost", "127.0.0.1", "::1", "[::1]"];
/// The one route a page of the platform's (its sign-in hand-off, served by
/// the API or the web app) calls from the user's browser.
const PLATFORM_ROUTE: &str = "/v1/auth/callback";
/// Where an MCP server's OAuth sign-in redirects the browser back to; the
/// project-scoped form is `/v1/projects/{id}/mcp/oauth/callback`.
const MCP_OAUTH_ROUTE: &str = "/v1/mcp/oauth/callback";

/// Who may call the API, checked before anything else sees a request.
///
/// The API has no authentication: whatever reaches it is trusted. So a
/// request must name this machine as its `Host`, which turns away DNS
/// rebinding (a site pointing its own name at 127.0.0.1); and a browser's
/// request must come from a page of this machine's, from an origin listed
/// in `cors_origins`, or be the sign-in hand-off of the platform or web app. Clients that
/// aren't browsers send no `Origin` and pass, as does the desktop app's
/// renderer, which sends none either.
///
/// Allowed origins get Starlette's CORS answers, as configured by the
/// Python app: `allow_credentials=True`, every method and header allowed.
#[derive(Debug, Clone)]
struct Guard {
    /// Origins listed in `cors_origins`.
    origins: Vec<String>,
    allow_all_origins: bool,
    /// The platform's and web app's origins, allowed on `PLATFORM_ROUTE`
    /// only.
    platform_origins: Vec<String>,
    /// Hosts listed in `allowed_hosts`, lower-case.
    hosts: Vec<String>,
    allow_all_hosts: bool,
}

/// The comma-separated entries of `list`, trimmed, without empty ones.
fn listed(list: &str) -> Vec<String> {
    list.split(',').map(str::trim).filter(|e| !e.is_empty()).map(str::to_string).collect()
}

/// `name`, a host without its port, is this machine's loopback.
fn is_loopback(name: &str) -> bool {
    let name = name.trim_end_matches('.').to_ascii_lowercase();
    LOOPBACK_HOSTS.contains(&name.as_str()) || name.ends_with(".localhost")
}

/// The host of a `Host` header value, without its port: `[::1]:80` is
/// `[::1]`, `localhost:3000` is `localhost`.
fn host_name(host: &str) -> &str {
    if host.starts_with('[') {
        return host.find(']').map_or(host, |end| &host[..=end]);
    }
    host.rsplit_once(':').filter(|(_, port)| port.bytes().all(|b| b.is_ascii_digit())).map_or(host, |(name, _)| name)
}

/// `scheme://host[:port]` of `url`, as browsers send it in `Origin`.
fn origin_of(url: &str) -> Option<String> {
    let url = url::Url::parse(url).ok()?;
    let origin = url.origin();
    origin.is_tuple().then(|| origin.ascii_serialization())
}

/// `path` is where another site's sign-in sends the browser back to: the
/// platform's hand-off, or an MCP server's OAuth redirect.
fn is_redirect_target(path: &str) -> bool {
    let project_scoped = path
        .strip_prefix("/v1/projects/")
        .and_then(|rest| rest.strip_suffix(MCP_OAUTH_ROUTE.trim_start_matches("/v1")))
        .is_some_and(|id| !id.is_empty() && !id.contains('/'));
    path == PLATFORM_ROUTE || path == MCP_OAUTH_ROUTE || project_scoped
}

/// `path` is an image the image tool made (`/v1/images/{name}`).  A client
/// shows one as the `src` of an image in the markdown it renders, which a
/// browser fetches from the page's site without an `Origin`.
fn is_generated_image(path: &str) -> bool {
    path.strip_prefix("/v1/images/").is_some_and(|name| !name.is_empty() && !name.contains('/'))
}

impl Guard {
    fn from_settings(cors_origins: &str, allowed_hosts: &str, platform_urls: &[&str]) -> Self {
        let origins = listed(cors_origins);
        let hosts: Vec<String> = listed(allowed_hosts).into_iter().map(|h| h.to_ascii_lowercase()).collect();
        Guard {
            allow_all_origins: origins.iter().any(|o| o == "*"),
            origins,
            platform_origins: platform_urls.iter().filter_map(|url| origin_of(url)).collect(),
            allow_all_hosts: hosts.iter().any(|h| h == "*"),
            hosts,
        }
    }

    /// The request names this machine, or a host listed, or none at all,
    /// as only a client that isn't a browser can send.
    fn is_allowed_host(&self, headers: &HeaderMap) -> bool {
        let Some(host) = headers.get("host").and_then(|v| v.to_str().ok()) else { return true };
        let name = host_name(host.trim());
        self.allow_all_hosts || is_loopback(name) || self.hosts.iter().any(|h| h.eq_ignore_ascii_case(name))
    }

    /// A browser at `origin` may make a `method` request of `path`: a page
    /// of this machine's, one listed, or the sign-in hand-off of the
    /// platform or web app.
    fn is_allowed_origin(&self, origin: &str, path: &str, method: &str) -> bool {
        let local = url::Url::parse(origin)
            .ok()
            .filter(|u| matches!(u.scheme(), "http" | "https"))
            .and_then(|u| u.host_str().map(is_loopback))
            .unwrap_or(false);
        let platform =
            self.platform_origins.iter().any(|o| o == origin) && path == PLATFORM_ROUTE && method == "POST";
        self.allow_all_origins || local || platform || self.origins.iter().any(|o| o == origin)
    }

    /// A browser's request from another site that sent no `Origin`, as an
    /// `<img>`, a link or a form's GET makes: one a page couldn't make in
    /// `cors` mode, where `Origin` is always sent. Only a sign-in sending
    /// the browser back is let through: the platform's hand-off as a link
    /// (the fallback for engines that block its POST), or an MCP server's
    /// OAuth redirect. The desktop app's renderer sends
    /// `cors`-mode requests with no `Origin`, so it isn't one.
    ///
    /// Reading a generated image is let through as well: the desktop app
    /// shows one as an `<img>`, which is exactly such a request. It changes
    /// nothing, its name is one only the tool's reply gives out, and another
    /// site's page can't read what comes back.
    fn is_cross_site_without_origin(headers: &HeaderMap, path: &str, method: &Method) -> bool {
        let header = |name: &str| headers.get(name).and_then(|v| v.to_str().ok()).unwrap_or_default();
        let (site, mode) = (header("sec-fetch-site"), header("sec-fetch-mode"));
        if site != "cross-site" || mode == "cors" {
            return false;
        }
        if method == Method::GET && is_generated_image(path) {
            return false;
        }
        !(mode == "navigate" && method == Method::GET && is_redirect_target(path))
    }

    /// The answer to a preflight (`OPTIONS` with
    /// `Access-Control-Request-Method`) from an allowed `origin`.
    fn preflight(&self, origin: &str, headers: &HeaderMap) -> Response {
        let requested_method =
            headers.get("access-control-request-method").and_then(|v| v.to_str().ok()).unwrap_or_default();
        let requested_headers = headers.get("access-control-request-headers").cloned();

        let mut out = HeaderMap::new();
        // allow_credentials=True makes the allowed origin explicit, so the
        // origin is set rather than "*".
        out.insert("vary", HeaderValue::from_static("Origin"));
        out.insert("access-control-allow-methods", HeaderValue::from_static(CORS_ALL_METHODS));
        out.insert("access-control-max-age", HeaderValue::from_static(CORS_MAX_AGE));
        out.insert("access-control-allow-credentials", HeaderValue::from_static("true"));
        if let Ok(value) = HeaderValue::from_str(origin) {
            out.insert("access-control-allow-origin", value);
        }
        // Every header is allowed, so any requested ones are mirrored back.
        if let Some(requested_headers) = requested_headers {
            out.insert("access-control-allow-headers", requested_headers);
        }

        let (status, text) = if CORS_ALL_METHODS.split(", ").any(|m| m == requested_method) {
            (StatusCode::OK, "OK".to_string())
        } else {
            (StatusCode::BAD_REQUEST, "Disallowed CORS method".to_string())
        };
        let mut response = (status, text).into_response();
        response.headers_mut().extend(out);
        response
    }

    /// Decorate a simple (non-preflight) response to an allowed `origin`.
    fn simple(&self, origin: &str, has_cookie: bool, response: &mut Response) {
        let headers = response.headers_mut();
        headers.insert("access-control-allow-credentials", HeaderValue::from_static("true"));
        // `*` only when any origin is allowed and no cookie came; else the
        // origin itself, which credentials need.
        if self.allow_all_origins && !has_cookie {
            headers.insert("access-control-allow-origin", HeaderValue::from_static("*"));
            return;
        }
        if let Ok(value) = HeaderValue::from_str(origin) {
            headers.insert("access-control-allow-origin", value);
            let vary = match headers.get("vary").and_then(|v| v.to_str().ok()) {
                Some(existing) => format!("{existing}, Origin"),
                None => "Origin".to_string(),
            };
            if let Ok(vary) = HeaderValue::from_str(&vary) {
                headers.insert("vary", vary);
            }
        }
    }

    async fn call(self: Arc<Self>, request: Request, next: Next) -> Response {
        let headers = request.headers();
        let path = request.uri().path().to_string();
        if !self.is_allowed_host(headers) {
            let host = headers.get("host").and_then(|v| v.to_str().ok()).unwrap_or_default();
            return refuse(&format!("Host {host:?} is not allowed; set SLP_API_ALLOWED_HOSTS to allow it"));
        }
        let Some(origin) = headers.get("origin").and_then(|v| v.to_str().ok()).map(str::to_string) else {
            if Self::is_cross_site_without_origin(headers, &path, request.method()) {
                return refuse("Requests from another site are not allowed");
            }
            return next.run(request).await;
        };
        let preflight = request.method() == Method::OPTIONS && headers.contains_key("access-control-request-method");
        let method = match preflight {
            true => headers.get("access-control-request-method").and_then(|v| v.to_str().ok()).unwrap_or_default(),
            false => request.method().as_str(),
        };
        if !self.is_allowed_origin(&origin, &path, method) {
            return refuse(&format!("Origin {origin:?} is not allowed; set SLP_API_CORS_ORIGINS to allow it"));
        }
        if preflight {
            return self.preflight(&origin, headers);
        }
        let has_cookie = headers.contains_key("cookie");
        let mut response = next.run(request).await;
        self.simple(&origin, has_cookie, &mut response);
        response
    }
}

/// A request the guard turns away: 403, with why, logged.
fn refuse(why: &str) -> Response {
    tracing::warn!(target: LogTarget::SERVER, "Refused a request: {}", why);
    (StatusCode::FORBIDDEN, Json(json!({ "detail": why }))).into_response()
}

/// Wrap `router` (outermost) in the request guard.
fn with_guard(router: Router) -> Router {
    let settings = api_settings();
    let platform_urls = [settings.slp_api_base.as_str(), settings.slp_app_url.as_str()];
    let guard = Arc::new(Guard::from_settings(&settings.cors_origins, &settings.allowed_hosts, &platform_urls));
    Router::new().fallback_service(router).layer(axum::middleware::from_fn(move |request: Request, next: Next| {
        let guard = Arc::clone(&guard);
        async move { guard.call(request, next).await }
    }))
}

/// The pool routing should use, as the routing layer's provider.
fn pool_provider() -> PoolProvider {
    Arc::new(|| get_pool().map(|pool| pool as Arc<dyn AgentPool>))
}

/// Build the application router: every API router plus `/health`, `/agents`
/// and `/`, wrapped (outermost first) in the request guard → project
/// routing → project binding.  Lifespan is not run here; see [`serve`].
pub fn app() -> Router {
    let routes = Router::new()
        .merge(routers::auth_router())
        .merge(routers::chat_router())
        .merge(routers::chat_summary_router())
        .merge(routers::documents_router())
        .merge(routers::projects_router())
        .merge(routers::assets_router())
        .merge(routers::images_router())
        .merge(routers::mcp_servers_router())
        .merge(routers::mcp_catalog_router())
        .merge(routers::models_router())
        .merge(routers::init_router())
        .merge(routers::skills_router())
        .merge(routers::users_router())
        .merge(routers::payments_router())
        .merge(routers::feedback_router())
        .merge(routers::project_io_router())
        .merge(routers::releases_router())
        .merge(routers::web_search_router())
        .merge(routers::cloud_usage_router())
        .merge(routers::storage_router())
        .merge(routers::downloads_router())
        .merge(routers::audio_router())
        .merge(crate::api::openapi::router())
        .route("/health", get(health_check))
        .route("/agents", get(agents))
        .route("/", get(root))
        // Starlette's answers for an unknown path and a known path with the
        // wrong method.
        .fallback(not_found)
        .method_not_allowed_fallback(method_not_allowed);

    // The stack below ends up guard → project routing → project binding →
    // routers.
    //
    // Bind each request to the project it addresses before anything resolves
    // one.  Innermost of the three: only a request this process is actually
    // going to serve needs a binding.
    let routes = ProjectScopeMiddleware::layer(routes);

    // A project-scoped request is forwarded to the child that owns the
    // project instead of reaching this app's routers at all.  Inside the
    // guard deliberately: a preflight is answered there without a handler, and
    // routing it would cold-start a project agent to answer an OPTIONS.
    // Falls straight through when there is no pool — in a child, and under
    // the --no-supervised fallback.
    let routes = with_project_routing(routes, pool_provider());

    with_guard(routes)
}

/// Fill the `LlamaCpp`-specific fields of the health report.  `None` stops
/// early, as the Python's `except Exception: pass` did around the block.
fn llama_health(llm: &dyn BaseLLM, result: &mut Map<String, Value>) -> Option<()> {
    let llama = llm.as_any().downcast_ref::<LlamaCpp>()?;
    result.insert("n_ctx".into(), json!(llm.get_max_tokens()));
    // Model file size
    let model_path = llama.model.model_path();
    if !model_path.is_empty() {
        let model_size = std::fs::metadata(&model_path).ok()?.len();
        result.insert("model_size_bytes".into(), json!(model_size));
    }
    // n_gpu_layers and flash_attn from the Llama instance
    result.insert("n_gpu_layers".into(), json!(llama.model.n_gpu_layers()));
    result.insert("flash_attn".into(), json!(llama.model.flash_attn()));
    // Quantization type from GGUF metadata.  GGUF file_type is a numeric
    // code — map to human-readable labels.
    let metadata = llama.model.metadata();
    let mut keys: Vec<&String> = metadata.keys().collect();
    keys.sort();
    for key in keys {
        if key.contains("file_type") || key.contains("ftype") {
            let raw = metadata[key].trim().to_string();
            let label = GGUF_FTYPE_MAP
                .iter()
                .find(|(code, _)| *code == raw)
                .map(|(_, label)| label.to_string())
                .unwrap_or_else(|| metadata[key].clone());
            result.insert("quantization".into(), json!(label));
            break;
        }
    }
    // Fallback: check GGUF filename for quant hint (e.g. Q4_K_M)
    if !result.contains_key("quantization") && !model_path.is_empty() {
        let basename = Path::new(&model_path).file_name().map(|n| n.to_string_lossy().into_owned());
        if let Some(captures) = basename.as_deref().and_then(|b| QUANT_IN_NAME.captures(b)) {
            result.insert("quantization".into(), json!(captures[1].to_uppercase()));
        }
    }
    Some(())
}

/// Indexer status plus the indexed documents of the current project.  `None`
/// stops early, as the Python's `except Exception: pass` did.
fn indexing_health(model_service: &ModelService, result: &mut Map<String, Value>) -> Option<()> {
    let queue = Arc::clone(&*model_service.task_queue.read());
    let indexer_status = best_effort(|| queue.get_status(Some("indexer"))).ok()?;
    if let Some(status) = indexer_status.as_object()
        && !status.is_empty()
        && !status.contains_key("error")
    {
        let mut indexing = Map::new();
        indexing.insert("status".into(), status.get("status").cloned().unwrap_or(Value::Null));
        indexing.insert("queued".into(), status.get("queued").cloned().unwrap_or(json!(0)));
        if let Some(workspace) = status.get("workspace") {
            indexing.insert("workspace".into(), workspace.clone());
        }
        result.insert("indexing".into(), Value::Object(indexing));
    }
    let shared = Workspace::get_instance()?;
    let workspace = shared.read();
    let project = workspace.current_project()?;
    let documents: Vec<Value> = project
        .documents
        .iter()
        .filter(|doc| doc.status == DocumentStatus::Indexed)
        .filter_map(|doc| serde_json::to_value(doc.to_info(Some(&project.project_dir))).ok())
        .collect();
    // A KeyError in the Python when the indexer reported nothing.
    let indexing = result.get_mut("indexing")?.as_object_mut()?;
    indexing.insert("documents".into(), Value::Array(documents));
    Some(())
}

/// How long the supervisor waits on a project agent's `/health` before
/// reporting without its indexing section.  Short: the desktop app polls
/// `/health` every few seconds, and a slow child must not stall that.
const DELEGATED_HEALTH_TIMEOUT: Duration = Duration::from_secs(2);

/// Under the supervisor the indexer runs in each project's agent, so this
/// process has no indexer task and [`indexing_health`] adds nothing.  Clients
/// that poll the bare `/health` (the desktop app does) then never see a
/// document turn indexed.  Fill the gap from the current project's agent.
///
/// Only an agent that is already running is asked — `running`, not `ensure`:
/// a health poll must not cold-start a project, and asking the child directly
/// rather than through routing leaves its idle clock alone, so the poll does
/// not keep an idle agent resident either.
///
/// Async, and called from the handler rather than [`health_status`]: that
/// runs on a blocking thread inside the runtime, where `reqwest::blocking`
/// panics as it tears its own runtime down.
async fn delegated_indexing_health() -> Option<Value> {
    let pool = get_pool()?;
    // From disk, not the singleton: this process does not own the workspace
    // under the supervisor, and an import here resets the singleton, so it is
    // empty or behind exactly when a new project has documents to index.
    let project_id = Workspace::load()?.current_project()?.id.clone();
    let record = pool.running(&project_id)?;
    let client = reqwest::Client::builder().timeout(DELEGATED_HEALTH_TIMEOUT).build().ok()?;
    let response = client.get(format!("{}/health", record.base_url())).send().await.ok()?;
    let mut child: Map<String, Value> = response.json().await.ok()?;
    child.remove("indexing")
}

/// Memory pressure: the estimated total footprint of every enabled model the
/// orchestrator could load against device memory.
fn memory_percent(model_service: &ModelService) -> Option<i64> {
    let _ = model_service;
    let mut total_model_bytes: u64 = 0;
    if let Some(shared) = Workspace::get_instance() {
        let workspace = shared.read();
        let project = workspace.current_project();
        for m in &workspace.models {
            if !(workspace.effective_model_enabled(&m.model_name, project)
                && workspace.effective_model_downloaded(&m.model_name))
            {
                continue;
            }
            let model_dir = workspace.model_dir_for(&m.model_id);
            let (gguf, mmproj) = ModelService::find_model_ggufs(&model_dir);
            for file in [gguf, mmproj].into_iter().flatten() {
                if let Ok(meta) = std::fs::metadata(&file) {
                    total_model_bytes += meta.len();
                }
            }
        }
    }

    let mut system = sysinfo::System::new();
    let pid = sysinfo::Pid::from_u32(std::process::id());
    system.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    let mem_rss = system.process(pid)?.memory();
    let overhead = mem_rss.saturating_sub(total_model_bytes);
    let estimated_total = total_model_bytes + overhead;

    // VRAM is not probed (the Vulkan backend manages discrete-GPU memory);
    // report against system/unified RAM, which is correct for Apple Silicon
    // and CPU and a reasonable proxy otherwise.
    system.refresh_memory();
    let mem_total = system.total_memory();
    if mem_total == 0 {
        return None;
    }
    Some((estimated_total as f64 / mem_total as f64 * 100.0) as i64)
}

/// The synchronous body of [`health_check`].
pub fn health_status() -> Map<String, Value> {
    get_api_client().flush_token_usage();

    let model_service = get_model_service();
    let cwd = match Workspace::get_instance() {
        Some(workspace) => workspace.read().workspace_dir.clone(),
        None => std::env::current_dir().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
    };
    let mut result = Map::new();
    result.insert("status".into(), json!("healthy"));
    result.insert("cwd".into(), json!(cwd));
    result.insert("model_loaded".into(), json!(model_service.is_loaded()));
    result.insert("model_name".into(), json!(model_service.model_name.read().clone()));

    if let Some(llm) = model_service.get_llm()
        && is_llama_cpp_instance(llm.as_ref())
    {
        let _ = best_effort(|| llama_health(llm.as_ref(), &mut result));
    }

    // Indexer status + indexed documents
    let _ = best_effort(|| indexing_health(&model_service, &mut result));

    // Memory pressure: estimate total footprint of all enabled models that
    // the orchestrator could load vs device memory.  This tells the desktop
    // app whether the full model set fits before anything is actually loaded.
    if let Ok(Some(percent)) = best_effort(|| memory_percent(&model_service)) {
        result.insert("memory_percent".into(), json!(percent));
    }

    result
}

/// `GET /health` — model, indexing and memory-pressure status.
#[utoipa::path(
    get,
    path = "/health",
    tag = "system",
    summary = "Health check",
    description = "Model, indexing and memory-pressure status.",
    responses((status = 200, description = "OK", body = serde_json::Value))
)]
pub async fn health_check() -> Json<Map<String, Value>> {
    let mut result = match tokio::task::spawn_blocking(health_status).await {
        Ok(result) => result,
        Err(e) if e.is_panic() => std::panic::resume_unwind(e.into_panic()),
        Err(e) => panic!("health check task failed: {e}"),
    };
    if !result.contains_key("indexing")
        && let Some(indexing) = delegated_indexing_health().await
    {
        result.insert("indexing".into(), indexing);
    }
    Json(result)
}

/// `GET /agents` — what is actually running: the supervisor, the model host,
/// each project.  `{"supervised": false, "agents": []}` without a supervisor.
///
/// `slp agent status` used to describe one process, because there was one.
/// With a process per project the interesting questions are which projects
/// are resident, on which ports, and what each is costing in RSS.
#[utoipa::path(
    get,
    path = "/agents",
    tag = "system",
    summary = "List running agents",
    description = "The supervisor, the model host and each project agent.",
    responses((status = 200, description = "Supervisor status and running project agents", body = serde_json::Value))
)]
pub async fn agents() -> Json<Value> {
    let Some(supervisor) = get_supervisor() else {
        return Json(json!({"supervised": false, "agents": []}));
    };
    let status = tokio::task::spawn_blocking(move || supervisor.status())
        .await
        .unwrap_or_else(|e| std::panic::resume_unwind(e.into_panic()));
    let mut body = Map::new();
    body.insert("supervised".into(), json!(true));
    body.extend(status);
    Json(Value::Object(body))
}

/// Starlette's 404 for a path no route matches: `{"detail": "Not Found"}`.
async fn not_found() -> Response {
    json_response(StatusCode::NOT_FOUND, json!({"detail": "Not Found"}))
}

/// Starlette's 405 for a route that exists under other methods:
/// `{"detail": "Method Not Allowed"}`.
async fn method_not_allowed() -> Response {
    json_response(StatusCode::METHOD_NOT_ALLOWED, json!({"detail": "Method Not Allowed"}))
}

/// `GET /` — root endpoint.
#[utoipa::path(
    get,
    path = "/",
    tag = "system",
    summary = "Root",
    description = "",
    responses((status = 200, description = "OK", body = serde_json::Value))
)]
pub async fn root() -> Json<Value> {
    Json(json!({
        "message": "Smartloop agent is healthy and running",
        "health": "/health",
    }))
}

/// After binding: write the actual port to [`PORT_FILE`] and adopt it in the
/// settings (`_PortCapturingServer.startup`).
pub fn capture_bound_port(port: u16) -> std::io::Result<()> {
    if let Some(parent) = Path::new(PORT_FILE.as_str()).parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(PORT_FILE.as_str(), port.to_string())?;
    adopt_bound_port(port);
    Ok(())
}

/// Make the port this server bound the one the settings report.
///
/// Started on port 0 the settings still say 0 after the bind, and they are
/// what the MCP OAuth redirect and the in-process MCP base URL are built from.
/// Sets `SLP_API_PORT` (children inherit it), `API_SETTINGS.api_port`, and the
/// supervisor's registry record when one is running.
pub fn adopt_bound_port(port: u16) {
    adopt_bound_port_with(port, get_supervisor())
}

/// [`adopt_bound_port`] with the supervisor supplied explicitly (test seam
/// for `patch.object(main, "get_supervisor", ...)`).
pub fn adopt_bound_port_with(port: u16, supervisor: Option<Arc<Supervisor>>) {
    // SAFETY: called once at startup, right after the bind, before any
    // project child is spawned from this environment.
    unsafe { std::env::set_var("SLP_API_PORT", port.to_string()) };
    API_SETTINGS.write().api_port = port;
    if let Some(supervisor) = supervisor {
        supervisor.registry.set_supervisor(i64::from(std::process::id()), port);
    }
}

/// The running log listener (`app.state.log_listener`).
pub static LOG_LISTENER: Lazy<Mutex<Option<Arc<QueueListener>>>> = Lazy::new(|| Mutex::new(None));

/// Install the shared log queue, root queue handler, and parent listener;
/// stashes the listener in [`LOG_LISTENER`] so lifespan shutdown can stop it.
pub fn install_centralized_logging() {
    let queue = make_log_queue();
    // Root stays at INFO so dependencies (html5ever, llama.cpp) never log
    // at DEBUG; only "smartloop" is lifted below.
    setup_root_logging(&queue, "INFO");
    // The CLI entry point clamps "smartloop" to WARNING to keep the
    // interactive `slp` shell quiet — but the server is launched from that
    // same entry point, so it inherits that gag.  Lift it only when the user
    // has explicitly asked for DEBUG; at INFO (the default, used by the
    // shipped desktop build) the gag stays so server.log only accumulates
    // access lines + warnings/errors, not the full orchestrator / DAG /
    // planner / explorer / MCP trace.
    let mut log_level = api_settings().log_level.to_uppercase();
    if log_level.is_empty() {
        log_level = "INFO".to_string();
    }
    if log_level == "DEBUG" {
        get_logger("smartloop").set_level("DEBUG");
    }
    open_timing_log("server");
    let home_dir = APP_SETTINGS.read().home_dir();
    let mut options = ListenerOptions::new(home_dir);
    options.file_level = log_level.as_str().into();
    match start_listener(&queue, options) {
        Ok(listener) => *LOG_LISTENER.lock() = Some(listener),
        Err(e) => eprintln!("Could not start the log listener: {e}"),
    }
}

/// Under `SLP_TIMING`, name this process in the timing log and let each
/// request's timing summary through the `smartloop` gag.
pub fn open_timing_log(process: &str) {
    if crate::utils::timing::on() {
        crate::utils::timing::set_process(process);
        get_logger(crate::utils::timing::LOG_TARGET).set_level("INFO");
    }
}

/// Why a serve loop ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServeExit {
    /// Ctrl-C (Python's `KeyboardInterrupt`).
    Interrupted,
    /// SIGTERM.
    Terminated,
    /// A programmatic shutdown request (`server.should_exit = True`).
    Requested,
}

/// Wait for Ctrl-C, SIGTERM or `requested` (whichever comes first).
async fn shutdown_signal(requested: Option<Arc<Notify>>) -> ServeExit {
    let ctrl_c = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(_) => std::future::pending::<()>().await,
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    let requested = async {
        match requested {
            Some(notify) => notify.notified().await,
            None => std::future::pending::<()>().await,
        }
    };
    tokio::select! {
        _ = ctrl_c => ServeExit::Interrupted,
        _ = terminate => ServeExit::Terminated,
        _ = requested => ServeExit::Requested,
    }
}

/// Start winding down once a shutdown signal arrives.
///
/// Graceful shutdown waits for open responses, and a model download is one
/// for as long as it runs, so running downloads are interrupted: they stop at
/// the next chunk and keep their bytes for the next run to resume.
fn begin_shutdown() {
    let interrupted = crate::model::downloader::cancellation::interrupt_all();
    if interrupted > 0 {
        tracing::info!(
            target: LogTarget::SERVER,
            "Interrupting {interrupted} download(s); they resume on the next run"
        );
    }
}

/// Log one request in common access-log form, with tokens redacted
/// from the request line.
async fn access_log(request: Request, next: Next) -> Response {
    let client = request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(addr)| addr.to_string())
        .unwrap_or_else(|| "-".to_string());
    let method = request.method().clone();
    let path = request.uri().path_and_query().map(|p| p.as_str().to_string()).unwrap_or_else(|| "/".into());
    let version = match request.version() {
        http::Version::HTTP_10 => "1.0",
        http::Version::HTTP_2 => "2",
        http::Version::HTTP_3 => "3",
        _ => "1.1",
    };
    let response = next.run(request).await;
    let status = response.status();
    tracing::info!(
        target: LogTarget::ACCESS,
        "{} - \"{} {} HTTP/{}\" {} {}",
        client,
        method,
        redact_tokens(&path),
        version,
        status.as_u16(),
        status.canonical_reason().unwrap_or("")
    );
    response
}

/// Serve [`app`] on an already-bound `listener` until a shutdown signal,
/// running lifespan startup before and shutdown after.  With `capture_port`
/// the bound port is written to [`PORT_FILE`] and adopted in the settings.
pub async fn serve_listener(
    listener: tokio::net::TcpListener,
    capture_port: bool,
    shutdown: Option<Arc<Notify>>,
) -> anyhow::Result<ServeExit> {
    tracing::info!(target: LogTarget::SERVER, "Started server process [{}]", std::process::id());
    tracing::info!(target: LogTarget::SERVER, "Waiting for application startup.");
    let state = lifespan_startup().await;
    tracing::info!(target: LogTarget::SERVER, "Application startup complete.");

    let local = listener.local_addr()?;
    if capture_port && let Err(e) = capture_bound_port(local.port()) {
        lifespan_shutdown(state).await;
        return Err(e.into());
    }
    tracing::info!(
        target: LogTarget::SERVER,
        "Smartloop API running on http://{}:{} (Press CTRL+C to quit)",
        local.ip(),
        local.port()
    );

    let router = app().layer(axum::middleware::from_fn(access_log));
    let exit = Arc::new(Mutex::new(ServeExit::Requested));
    let exit_slot = Arc::clone(&exit);
    let result = axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(async move {
            let reason = shutdown_signal(shutdown).await;
            *exit_slot.lock() = reason;
            tracing::info!(target: LogTarget::SERVER, "Shutting down");
            begin_shutdown();
        })
        .await;

    tracing::info!(target: LogTarget::SERVER, "Waiting for application shutdown.");
    lifespan_shutdown(state).await;
    tracing::info!(target: LogTarget::SERVER, "Application shutdown complete.");
    tracing::info!(target: LogTarget::SERVER, "Finished server process [{}]", std::process::id());
    result?;
    let reason = *exit.lock();
    Ok(reason)
}

/// Bind `host:port`, capture the bound port, run lifespan startup, serve
/// [`app`] until Ctrl-C / shutdown, then run lifespan shutdown.
pub async fn serve(host: &str, port: u16) -> anyhow::Result<ServeExit> {
    serve_on(host, port, None).await
}

/// [`serve`] with an optional programmatic shutdown trigger.
pub async fn serve_on(host: &str, port: u16, shutdown: Option<Arc<Notify>>) -> anyhow::Result<ServeExit> {
    // Run the lifespan startup before binding so a supervisor started during
    // startup sees the configured port first and is corrected by the port
    // capture afterwards.
    tracing::info!(target: LogTarget::SERVER, "Started server process [{}]", std::process::id());
    tracing::info!(target: LogTarget::SERVER, "Waiting for application startup.");
    let state = lifespan_startup().await;
    tracing::info!(target: LogTarget::SERVER, "Application startup complete.");

    let listener = match tokio::net::TcpListener::bind((host, port)).await {
        Ok(listener) => listener,
        Err(e) => {
            tracing::error!(
                target: LogTarget::SERVER,
                "[Errno {}] error while attempting to bind on address ('{}', {}): {}",
                e.raw_os_error().unwrap_or(0),
                host,
                port,
                e
            );
            tracing::info!(target: LogTarget::SERVER, "Waiting for application shutdown.");
            lifespan_shutdown(state).await;
            tracing::info!(target: LogTarget::SERVER, "Application shutdown complete.");
            return Err(e.into());
        }
    };
    let local = listener.local_addr()?;
    if let Err(e) = capture_bound_port(local.port()) {
        lifespan_shutdown(state).await;
        return Err(e.into());
    }
    tracing::info!(
        target: LogTarget::SERVER,
        "Smartloop API running on http://{}:{} (Press CTRL+C to quit)",
        host,
        local.port()
    );

    let router = app().layer(axum::middleware::from_fn(access_log));
    let exit = Arc::new(Mutex::new(ServeExit::Requested));
    let exit_slot = Arc::clone(&exit);
    let result = axum::serve(listener, router.into_make_service_with_connect_info::<SocketAddr>())
        .with_graceful_shutdown(async move {
            let reason = shutdown_signal(shutdown).await;
            *exit_slot.lock() = reason;
            tracing::info!(target: LogTarget::SERVER, "Shutting down");
            begin_shutdown();
        })
        .await;

    tracing::info!(target: LogTarget::SERVER, "Waiting for application shutdown.");
    lifespan_shutdown(state).await;
    tracing::info!(target: LogTarget::SERVER, "Application shutdown complete.");
    tracing::info!(target: LogTarget::SERVER, "Finished server process [{}]", std::process::id());
    result?;
    let reason = *exit.lock();
    Ok(reason)
}

/// A multi-threaded tokio runtime for the blocking entry points.
fn runtime() -> anyhow::Result<tokio::runtime::Runtime> {
    Ok(tokio::runtime::Builder::new_multi_thread().enable_all().build()?)
}

/// `<home_dir>/server.pid`.
fn pid_file_path() -> PathBuf {
    PathBuf::from(APP_SETTINGS.read().home_dir()).join("server.pid")
}

/// Write this process's pid to `pid_file`, creating its directory.
fn write_pid_file(pid_file: &Path) -> std::io::Result<()> {
    if let Some(parent) = pid_file.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(pid_file, std::process::id().to_string())
}

/// Run the server (for development/direct execution).  Writes/cleans the PID
/// and port files.  Blocking: builds its own tokio runtime.
pub fn run_server() {
    install_centralized_logging();

    // Write PID file for tracking
    let pid_file = pid_file_path();
    if let Err(e) = write_pid_file(&pid_file) {
        tracing::error!(target: LogTarget::SERVER, "Could not write the PID file: {}", e);
    }

    let version = APP_SETTINGS.read().version.clone();
    print_logo(version.as_deref());

    let settings = api_settings();
    let outcome = runtime().and_then(|rt| rt.block_on(serve(&settings.api_host, settings.api_port)));
    match outcome {
        Ok(ServeExit::Interrupted) => tracing::info!(target: LogTarget::SERVER, "Interrupted — server stopped"),
        Ok(_) => {}
        Err(e) => tracing::error!(target: LogTarget::SERVER, "Server failed: {}", e),
    }

    // Clean up PID and port files on exit
    let _ = std::fs::remove_file(&pid_file);
    let _ = std::fs::remove_file(PORT_FILE.as_str());
}

/// Start the API server in the foreground (blocking; builds its own tokio
/// runtime).  With `service`, auto-restart on crash with exponential backoff
/// (1s doubling to 60s, reset after 120s of stable uptime).
///
/// The server runs in-process (no forking) because accelerator contexts do
/// not survive a fork.
pub fn start_server_foreground(host: &str, port: u16, service: bool) -> anyhow::Result<()> {
    // Print logo before starting
    let version = APP_SETTINGS.read().version.clone();
    print_logo(version.as_deref());

    // PID file for tracking
    let pid_file = pid_file_path();
    write_pid_file(&pid_file)?;

    install_centralized_logging();

    const MAX_BACKOFF: u64 = 60; // seconds
    const BACKOFF_RESET_THRESHOLD: f64 = 120.0; // reset backoff after 2 min of stable uptime
    let mut backoff: u64 = 1;

    let rt = match runtime() {
        Ok(rt) => rt,
        Err(e) => {
            let _ = std::fs::remove_file(&pid_file);
            return Err(e);
        }
    };

    let result = (|| -> anyhow::Result<()> {
        loop {
            let start_ts = Instant::now();
            match rt.block_on(serve(host, port)) {
                Ok(ServeExit::Interrupted) => {
                    // Ctrl-C is someone stopping the agent, not a crash.  The
                    // lifespan shutdown has already run by the time this
                    // arrives — so the children and the model host are down —
                    // and all that is left is to leave, certainly without the
                    // restart-with-backoff below treating a deliberate stop as
                    // something to recover from.
                    tracing::info!(target: LogTarget::SERVER, "Interrupted — agent stopped");
                    break;
                }
                Ok(ServeExit::Terminated) => break,
                Ok(ServeExit::Requested) => {}
                Err(e) => {
                    if !service {
                        return Err(e);
                    }
                    tracing::error!(target: LogTarget::SERVER, "Server crashed: {:#}", e);
                }
            }

            if !service {
                break;
            }

            // The lifespan shutdown tore logging down (it detaches the root
            // queue handler from a listener that no longer drains), so bring
            // it back up before logging anything about the restart.
            install_centralized_logging();

            let uptime = start_ts.elapsed().as_secs_f64();
            if uptime >= BACKOFF_RESET_THRESHOLD {
                backoff = 1;
            }

            tracing::warn!(
                target: LogTarget::SERVER,
                "Server exited after {:.1}s — restarting in {}s ...",
                uptime,
                backoff
            );
            std::thread::sleep(Duration::from_secs(backoff));
            backoff = (backoff * 2).min(MAX_BACKOFF);

            // Re-write PID file for the same process
            write_pid_file(&pid_file)?;
        }
        Ok(())
    })();

    // Clean up the PID file on exit
    let _ = std::fs::remove_file(&pid_file);
    result
}

/// Build a response with `status` and a JSON `body` (helper for callers that
/// answer outside a router).
pub fn json_response(status: StatusCode, body: Value) -> Response {
    let mut response = Response::new(Body::from(body.to_string()));
    *response.status_mut() = status;
    response.headers_mut().insert(http::header::CONTENT_TYPE, HeaderValue::from_static("application/json"));
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_are_redacted() {
        assert_eq!(
            redact_tokens("GET /v1/x?access_token=abc&y=1&refresh_token=zz HTTP/1.1"),
            "GET /v1/x?access_token=<redacted>&y=1&refresh_token=<redacted> HTTP/1.1"
        );
    }

    #[test]
    fn quant_hint_in_file_name() {
        let caps = QUANT_IN_NAME.captures("gemma-3-4b-it-q4_k_m.gguf").unwrap();
        assert_eq!(caps[1].to_uppercase(), "Q4_K_M");
    }

    #[test]
    fn hosts_are_read_without_their_port() {
        assert_eq!(host_name("localhost:3000"), "localhost");
        assert_eq!(host_name("[::1]:80"), "[::1]");
        assert_eq!(host_name("127.0.0.1"), "127.0.0.1");
        assert!(is_loopback("LOCALHOST.") && is_loopback("app.localhost") && !is_loopback("localhost.evil.example"));
    }

    #[test]
    fn sign_ins_may_send_the_browser_back_to_their_callbacks() {
        assert!(is_redirect_target("/v1/auth/callback") && is_redirect_target("/v1/mcp/oauth/callback"));
        assert!(is_redirect_target("/v1/projects/p1/mcp/oauth/callback"));
        assert!(!is_redirect_target("/v1/projects//mcp/oauth/callback"));
        assert!(!is_redirect_target("/v1/projects/p1/x/mcp/oauth/callback"));
        assert!(!is_redirect_target("/v1/projects/p1/mcp/oauth/refresh"));
    }

    #[test]
    fn the_guard_takes_its_lists_from_the_settings() {
        let guard = Guard::from_settings("", "", &["https://api.smartloop.ai/v1", "https://app.smartloop.ai/"]);
        assert_eq!(guard.platform_origins, ["https://api.smartloop.ai", "https://app.smartloop.ai"]);
        let host = |h: &str| {
            let mut headers = HeaderMap::new();
            headers.insert("host", HeaderValue::from_str(h).unwrap());
            headers
        };
        assert!(guard.is_allowed_host(&host("127.0.0.1:1")) && !guard.is_allowed_host(&host("box.lan:1")));
        assert!(guard.is_allowed_origin("http://127.0.0.1:5000", "/v1/projects", "POST"));
        assert!(guard.is_allowed_origin("https://api.smartloop.ai", "/v1/auth/callback", "POST"));
        assert!(!guard.is_allowed_origin("https://api.smartloop.ai", "/v1/auth/callback", "GET"));
        assert!(guard.is_allowed_origin("https://app.smartloop.ai", "/v1/auth/callback", "POST"));
        assert!(!guard.is_allowed_origin("https://app.smartloop.ai", "/v1/projects", "POST"));
        assert!(!guard.is_allowed_origin("null", "/v1/projects", "GET"));
        assert!(!guard.is_allowed_origin("file://", "/v1/projects", "GET"));

        let opened = Guard::from_settings(" https://a.example , ", "box.lan, *", &["https://api.smartloop.ai"]);
        assert!(opened.is_allowed_origin("https://a.example", "/v1/projects", "GET"));
        assert!(!opened.is_allowed_origin("https://b.example", "/v1/projects", "GET"));
        assert!(opened.is_allowed_host(&host("anything:1")));
        assert!(Guard::from_settings("*", "", &[]).is_allowed_origin("https://b.example", "/", "GET"));
    }

    #[test]
    fn a_preflight_mirrors_its_origin_and_requested_headers() {
        let guard = Guard::from_settings("", "", &["https://api.smartloop.ai"]);
        let mut headers = HeaderMap::new();
        headers.insert("access-control-request-method", HeaderValue::from_static("POST"));
        headers.insert("access-control-request-headers", HeaderValue::from_static("content-type"));
        let response = guard.preflight("https://api.smartloop.ai", &headers);
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()["access-control-allow-origin"], "https://api.smartloop.ai");
        assert_eq!(response.headers()["access-control-allow-headers"], "content-type");
        headers.insert("access-control-request-method", HeaderValue::from_static("TRACE"));
        assert_eq!(guard.preflight("https://api.smartloop.ai", &headers).status(), StatusCode::BAD_REQUEST);
    }
}
