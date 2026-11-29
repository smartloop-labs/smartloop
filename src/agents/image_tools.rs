//! The framework's image tool: `image_create`.
//!
//! A model that calls tools draws: it writes the picture as SVG (a diagram,
//! a chart, an icon, an illustration), and the tool keeps it and answers with
//! where it is.  Every client gets it from here, like the web and document
//! tools (see [`web_tools`](crate::agents::web_tools)): the picture is served
//! by this API (`GET /v1/images/{name}`), so the address the tool returns is
//! one link that a client that renders markdown (Studio) shows as the image
//! and a terminal client (docent) shows as a link to open.
//!
//! The file is written as the model gave it and served so that nothing in it
//! runs (see `api::routers::images`): no script, no fetch, whatever the SVG
//! says.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use uuid::Uuid;

use crate::config::app_settings::AppSettings;

/// The tool's name, as the model calls it.
pub const IMAGE_CREATE: &str = "image_create";

/// The largest picture kept, in bytes: far past any diagram, short of a model
/// that never closes its markup.
pub const MAX_BYTES: usize = 512 * 1024;

/// The tool, as offered to the model.
pub fn image_create_tool() -> Value {
    json!({
        "type": "function",
        "function": {
            "name": IMAGE_CREATE,
            "description": "Create an image and show it to the user: a diagram, flowchart, chart, icon, logo or \
                            illustration, drawn as SVG. Give the complete SVG markup, with a viewBox and sizes that \
                            fit what it shows. Returns the markdown that displays the image; put that markdown in \
                            your answer where the image belongs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "svg": {"type": "string", "description": "The whole image as SVG markup, from <svg ...> to </svg>"},
                    "title": {"type": "string", "description": "A few words naming the image, shown where it can't be displayed"},
                },
                "required": ["svg"],
            },
        },
    })
}

/// The tool, as the list the framework offers.
pub fn definitions() -> Vec<Value> {
    vec![image_create_tool()]
}

/// Whether `name` is the image tool.
pub fn is_image_tool(name: &str) -> bool {
    name == IMAGE_CREATE
}

/// What the system prompt says of the image tool when it is on offer (`ours`,
/// the names the framework runs this turn).
pub fn guidance(ours: &[String]) -> Option<String> {
    ours.iter().any(|n| n == IMAGE_CREATE).then(|| {
        format!(
            "IMAGES: You can make images. When the user asks for a diagram, chart, icon, logo or drawing, or one \
             would explain the answer better than words, call the `{IMAGE_CREATE}` tool with the SVG and put the \
             markdown it returns in your answer. Never paste raw SVG into the answer, and never say you can't \
             create images."
        )
    })
}

/// What to say a call is doing, for the client's progress line.
pub fn describe(arguments: &str) -> String {
    match serde_json::from_str::<Value>(arguments).ok().as_ref().and_then(|a| a["title"].as_str()).map(str::trim) {
        Some(title) if !title.is_empty() => format!("Drawing {title}"),
        _ => "Drawing an image".to_string(),
    }
}

/// The SVG and title a call of `arguments` gives, or what to tell the model.
pub fn create_args(arguments: &str) -> Result<(String, String), String> {
    let arguments: Value = serde_json::from_str(arguments)
        .map_err(|e| format!("Error: the arguments aren't valid JSON ({e}); give {{\"svg\": \"<svg ...>...</svg>\"}}."))?;
    let Some(svg) = arguments["svg"].as_str().map(str::trim).filter(|s| !s.is_empty()) else {
        return Err("Error: no `svg` given; give {\"svg\": \"<svg ...>...</svg>\"}.".to_string());
    };
    let svg = markup(svg)?;
    let title = arguments["title"].as_str().map(str::trim).filter(|t| !t.is_empty()).unwrap_or("Image");
    Ok((svg, title.to_string()))
}

/// `svg` as the file is written: from its `<svg` to its `</svg>`, whatever a
/// model wrapped it in (a code fence, an XML declaration, a sentence), with
/// the SVG namespace it needs to be an image on its own.  `Err` says what is
/// wrong with it.
pub fn markup(svg: &str) -> Result<String, String> {
    let lower = svg.to_ascii_lowercase();
    let (Some(start), Some(end)) = (lower.find("<svg"), lower.rfind("</svg>")) else {
        return Err("Error: `svg` isn't complete SVG markup; it must run from <svg ...> to </svg>.".to_string());
    };
    if end < start {
        return Err("Error: `svg` isn't complete SVG markup; it must run from <svg ...> to </svg>.".to_string());
    }
    let mut body = svg[start..end + "</svg>".len()].to_string();
    if body.len() > MAX_BYTES {
        return Err(format!("Error: the SVG is too large ({} KB); draw it in under {} KB.", body.len() / 1024, MAX_BYTES / 1024));
    }
    // A file with no namespace is XML, not a picture, to whatever opens it.
    let tag_end = body.find('>').unwrap_or(body.len());
    if !body[..tag_end].contains("xmlns=") {
        body.insert_str("<svg".len(), " xmlns=\"http://www.w3.org/2000/svg\"");
    }
    Ok(body)
}

/// Where the framework keeps the images it made: `<home>/images`.
pub fn images_dir() -> PathBuf {
    Path::new(&AppSettings::new().home_dir()).join("images")
}

/// Whether `name` is a file name this tool gave out (`<uuid>.svg`): the only
/// names the images route serves, so a request can't walk out of the folder.
pub fn is_image_name(name: &str) -> bool {
    name.strip_suffix(".svg").is_some_and(|id| Uuid::parse_str(id).is_ok_and(|u| u.hyphenated().to_string() == id))
}

/// The address of the image `name`, as a client on this machine reaches it:
/// through the port the API is serving on.
pub fn image_url(name: &str, port: u16) -> String {
    format!("http://127.0.0.1:{port}/v1/images/{name}")
}

/// Keep `svg` in `dir` and give its file name.
pub fn save(dir: &Path, svg: &str) -> std::io::Result<String> {
    std::fs::create_dir_all(dir)?;
    let name = format!("{}.svg", Uuid::new_v4().hyphenated());
    std::fs::write(dir.join(&name), svg)?;
    Ok(name)
}

/// What goes back to the model for an image called `title`, kept at `url`.
pub fn created(title: &str, url: &str) -> String {
    // No brackets in the alt text: they would end it early.
    let alt: String = title.chars().filter(|c| !matches!(c, '[' | ']' | '\n' | '\r')).collect();
    format!(
        "The image is ready. Show it by putting this markdown in your answer, exactly as written:\n\n![{alt}]({url})\n\n\
         Don't repeat the SVG."
    )
}

/// Run a call of the tool with the model's `arguments`, keeping the image in
/// `dir` and addressing it through `port`: what goes back to the model.
/// Never fails: why the image couldn't be made is the result.
pub fn run(arguments: &str, dir: &Path, port: u16) -> String {
    let (svg, title) = match create_args(arguments) {
        Ok(args) => args,
        Err(e) => return e,
    };
    match save(dir, &svg) {
        Ok(name) => created(&title, &image_url(&name, port)),
        Err(e) => format!("The image couldn't be saved ({e}). Go on without it, and say so."),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CIRCLE: &str = r#"<svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>"#;

    #[test]
    fn a_call_gives_its_svg_and_title() {
        let (svg, title) = create_args(&json!({"svg": CIRCLE, "title": " A circle "}).to_string()).unwrap();
        assert!(svg.starts_with(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">"#), "{svg}");
        assert!(svg.ends_with("</svg>"));
        assert_eq!(title, "A circle");
        assert_eq!(create_args(&json!({"svg": CIRCLE}).to_string()).unwrap().1, "Image");
        assert!(create_args("{}").unwrap_err().contains("no `svg` given"));
        assert!(create_args("{oops").unwrap_err().contains("aren't valid JSON"));
    }

    #[test]
    fn the_markup_is_taken_out_of_what_wraps_it() {
        let fenced = format!("```svg\n<?xml version=\"1.0\"?>\n{CIRCLE}\n```");
        let svg = markup(&fenced).unwrap();
        assert!(svg.starts_with("<svg xmlns=") && svg.ends_with("</svg>"), "{svg}");
        // A namespace it already has is left alone.
        let own = r#"<svg xmlns="http://www.w3.org/2000/svg"><rect/></svg>"#;
        assert_eq!(markup(own).unwrap(), own);
        assert!(markup("<svg><circle/>").unwrap_err().contains("isn't complete SVG"));
        assert!(markup("a picture of a cat").unwrap_err().contains("isn't complete SVG"));
        let huge = format!("<svg>{}</svg>", "x".repeat(MAX_BYTES));
        assert!(markup(&huge).unwrap_err().contains("too large"));
    }

    #[test]
    fn only_names_the_tool_gave_out_are_images() {
        assert!(is_image_name("3f2b8c1e-9a4d-4c6b-8e1f-0a2b3c4d5e6f.svg"));
        assert!(!is_image_name("../3f2b8c1e-9a4d-4c6b-8e1f-0a2b3c4d5e6f.svg"));
        assert!(!is_image_name("3f2b8c1e-9a4d-4c6b-8e1f-0a2b3c4d5e6f.png"));
        assert!(!is_image_name("3F2B8C1E-9A4D-4C6B-8E1F-0A2B3C4D5E6F.svg"));
        assert!(!is_image_name("3f2b8c1e9a4d4c6b8e1f0a2b3c4d5e6f.svg"));
        assert!(!is_image_name("notes.svg") && !is_image_name(".svg") && !is_image_name(""));
    }

    #[test]
    fn a_call_keeps_the_image_and_says_how_to_show_it() {
        let dir = tempfile::tempdir().unwrap();
        let result = run(&json!({"svg": CIRCLE, "title": "A [red] circle"}).to_string(), dir.path(), 38540);
        let url = result.split("](").nth(1).and_then(|rest| rest.split(')').next()).unwrap().to_string();
        assert!(result.contains(&format!("![A red circle]({url})")), "{result}");
        let name = url.strip_prefix("http://127.0.0.1:38540/v1/images/").unwrap();
        assert!(is_image_name(name), "{name}");
        let kept = std::fs::read_to_string(dir.path().join(name)).unwrap();
        assert!(kept.starts_with("<svg xmlns=") && kept.contains("<circle"), "{kept}");
        // A bad call writes nothing.
        let before = std::fs::read_dir(dir.path()).unwrap().count();
        assert!(run(r#"{"svg": "not svg"}"#, dir.path(), 38540).contains("isn't complete SVG"));
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), before);
    }

    #[test]
    fn the_model_is_told_it_can_draw() {
        assert!(guidance(&[IMAGE_CREATE.to_string()]).unwrap().starts_with("IMAGES: You can make images."));
        assert_eq!(guidance(&["web_search".to_string()]), None);
        assert_eq!(describe(r#"{"title": "the login flow"}"#), "Drawing the login flow");
        assert_eq!(describe("{oops"), "Drawing an image");
    }
}
