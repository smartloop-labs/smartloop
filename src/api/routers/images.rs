//! The images the framework's `image_create` tool made, served as files.
//!
//! `GET /v1/images/{name}` answers the picture itself, so the address the
//! tool gave the model works wherever it lands: as the `src` of an image in
//! a client that renders markdown, or as a link opened from a terminal.
//!
//! The markup is a model's, and an SVG opened as a page can carry script.
//! It is served so that it can't: a content security policy that allows no
//! script, no network and no embedding, sandboxed, with its type fixed.

use axum::extract::Path;
use axum::http::header::{CACHE_CONTROL, CONTENT_SECURITY_POLICY, CONTENT_TYPE, X_CONTENT_TYPE_OPTIONS};
use axum::http::{HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;

use crate::agents::image_tools;

/// What a served image may do: draw itself, with its own inline styles and
/// fonts and images it carries as data.  Nothing runs and nothing is fetched.
pub const IMAGE_CSP: &str = "default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:; sandbox";

/// Routes under `/v1` (tag `images`).
pub fn router() -> Router {
    Router::new().route("/v1/images/{name}", get(get_image))
}

/// `GET /v1/images/{name}` — an image the image tool made, by the name it gave.
#[utoipa::path(
    get,
    path = "/v1/images/{name}",
    tag = "images",
    params(("name" = String, Path, description = "The image's file name, as the image tool gave it")),
    summary = "Get a generated image",
    description = "Serves an image the `image_create` tool made, as SVG.",
    responses((status = 200, description = "The image", content_type = "image/svg+xml"), (status = 404, description = "Not found"))
)]
pub async fn get_image(Path(name): Path<String>) -> Response {
    // Only the names the tool gives out: nothing else in the folder, and
    // nothing outside it.
    if !image_tools::is_image_name(&name) {
        return StatusCode::NOT_FOUND.into_response();
    }
    let path = image_tools::images_dir().join(&name);
    match tokio::fs::read(path).await {
        Ok(bytes) => (
            [
                (CONTENT_TYPE, HeaderValue::from_static("image/svg+xml; charset=utf-8")),
                (CONTENT_SECURITY_POLICY, HeaderValue::from_static(IMAGE_CSP)),
                (X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff")),
                // A name is one image for good.
                (CACHE_CONTROL, HeaderValue::from_static("private, max-age=31536000, immutable")),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_name_the_tool_never_gave_is_not_found() {
        for name in ["../secrets.svg", "notes.svg", "3f2b8c1e-9a4d-4c6b-8e1f-0a2b3c4d5e6f.png"] {
            assert_eq!(get_image(Path(name.to_string())).await.status(), StatusCode::NOT_FOUND, "{name}");
        }
        // A well-formed name with no file behind it.
        let missing = "00000000-0000-4000-8000-000000000000.svg".to_string();
        assert_eq!(get_image(Path(missing)).await.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn an_image_is_served_so_that_nothing_in_it_runs() {
        let dir = image_tools::images_dir();
        let name = image_tools::save(&dir, "<svg xmlns=\"http://www.w3.org/2000/svg\"><script>1</script></svg>").unwrap();
        let response = get_image(Path(name.clone())).await;
        let _ = std::fs::remove_file(dir.join(&name));
        assert_eq!(response.status(), StatusCode::OK);
        let headers = response.headers();
        assert_eq!(headers[CONTENT_TYPE], "image/svg+xml; charset=utf-8");
        assert_eq!(headers[X_CONTENT_TYPE_OPTIONS], "nosniff");
        let csp = headers[CONTENT_SECURITY_POLICY].to_str().unwrap();
        assert!(csp.contains("default-src 'none'") && csp.contains("sandbox") && !csp.contains("script-src"), "{csp}");
    }
}
