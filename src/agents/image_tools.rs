//! The framework's image tool: `image_create`.
//!
//! A model that calls tools draws: it writes the picture as SVG (a diagram,
//! a chart, an icon, an illustration, a whole poster), and the tool keeps it and answers with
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

use once_cell::sync::Lazy;
use regex::Regex;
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
            "description": "Create an image and show it to the user: a diagram, flowchart, chart, icon, logo, \
                            illustration, or a whole poster, banner or infographic with its text laid out, drawn as \
                            SVG. It draws vector art; it cannot produce a photograph. Give the complete SVG \
                            markup, with a viewBox and sizes that fit what it shows. Returns the markdown that \
                            displays the image; put that markdown in your answer where the image belongs.",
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
            "IMAGES: You can make images. When the user asks for a diagram, chart, icon, logo, drawing, poster, \
             banner or infographic, or one would explain the answer better than words, call the `{IMAGE_CREATE}` \
             tool with the SVG and put the markdown it returns in your answer. Draw from what you know and what \
             the conversation holds: look something up first only when the image needs facts you don't have. What you \
             make is drawn vector art, not a photograph: when the user asks for a photo or a photorealistic image, \
             draw the most detailed, shaded version you can and say in one sentence that it is a drawing, since \
             you can't produce photos. Don't call a drawing photorealistic. Never paste raw SVG into the answer, \
             and never say you can't create images at all."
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
    let body = svg[start..end + "</svg>".len()].to_string();
    if body.len() > MAX_BYTES {
        return Err(format!("Error: the SVG is too large ({} KB); draw it in under {} KB.", body.len() / 1024, MAX_BYTES / 1024));
    }
    // A model's slips that leave it unreadable to anything that shows it,
    // put right; what is still not XML goes back to the model to redo.
    let mut body = repaired(&body);
    if let Err(why) = well_formed(&body) {
        return Err(format!(
            "Error: the SVG isn't well-formed XML, so it can't be shown ({why}). Write it again: quote every \
             attribute value, write & as &amp; and < as &lt; in text, and close every element."
        ));
    }
    // A picture with a viewBox and no size has a shape but no size of its
    // own: a page that sizes its box to the picture gives it none, and it
    // doesn't show.  The viewBox's size is the one it was drawn at.
    let tag_end = body.find('>').unwrap_or(body.len());
    if let Some((width, height)) = unsized_view_box(&body[..tag_end]) {
        body.insert_str("<svg".len(), &format!(" width=\"{width}\" height=\"{height}\""));
    }
    // A file with no namespace is XML, not a picture, to whatever opens it.
    let tag_end = body.find('>').unwrap_or(body.len());
    if !body[..tag_end].contains("xmlns=") {
        body.insert_str("<svg".len(), " xmlns=\"http://www.w3.org/2000/svg\"");
    }
    Ok(body)
}

/// `svg` with the slips a model makes most put right: a bare `&` in text
/// ("Models & Tools") and an attribute value left unquoted (`x=-45`).
fn repaired(svg: &str) -> String {
    static BARE_AMPERSAND: Lazy<Regex> = Lazy::new(|| Regex::new(r"&(#[0-9]+;|#[xX][0-9a-fA-F]+;|[A-Za-z][A-Za-z0-9]*;)?").unwrap());
    static TAG: Lazy<Regex> = Lazy::new(|| Regex::new(r#"<[A-Za-z](?:[^<>"']|"[^"]*"|'[^']*')*>"#).unwrap());
    static UNQUOTED: Lazy<Regex> = Lazy::new(|| Regex::new(r#"(\s[A-Za-z_:][-A-Za-z0-9_:.]*)=([^\s"'=<>/`]+)"#).unwrap());
    let svg = BARE_AMPERSAND.replace_all(svg, |found: &regex::Captures| match found.get(1) {
        Some(_) => found[0].to_string(),
        None => "&amp;".to_string(),
    });
    TAG.replace_all(&svg, |tag: &regex::Captures| {
        // Quoted values are set aside, so only what was left bare is quoted.
        let mut out = String::with_capacity(tag[0].len() + 8);
        let mut rest = &tag[0];
        while let Some(at) = rest.find(['"', '\'']) {
            let quote = rest[at..].chars().next().unwrap_or('"');
            let end = rest[at + 1..].find(quote).map_or(rest.len(), |end| at + 1 + end + 1);
            out.push_str(&UNQUOTED.replace_all(&rest[..at], "$1=\"$2\""));
            out.push_str(&rest[at..end]);
            rest = &rest[end..];
        }
        out.push_str(&UNQUOTED.replace_all(rest, "$1=\"$2\""));
        out
    })
    .into_owned()
}

/// Whether `svg` is XML a browser will draw, or what is wrong with it.
fn well_formed(svg: &str) -> Result<(), String> {
    let mut reader = quick_xml::Reader::from_str(svg);
    let mut depth = 0usize;
    loop {
        let at = reader.buffer_position();
        let line = || svg[..(at as usize).min(svg.len())].matches('\n').count() + 1;
        match reader.read_event() {
            Err(e) => return Err(format!("line {}: {e}", line())),
            Ok(quick_xml::events::Event::Eof) if depth > 0 => return Err("an element is never closed".to_string()),
            Ok(quick_xml::events::Event::Eof) => return Ok(()),
            Ok(quick_xml::events::Event::Start(tag)) => {
                depth += 1;
                if let Some(e) = tag.attributes().find_map(Result::err) {
                    return Err(format!("line {}: {e}", line()));
                }
            }
            Ok(quick_xml::events::Event::Empty(tag)) => {
                if let Some(e) = tag.attributes().find_map(Result::err) {
                    return Err(format!("line {}: {e}", line()));
                }
            }
            Ok(quick_xml::events::Event::End(_)) => depth = depth.saturating_sub(1),
            Ok(_) => {}
        }
    }
}

/// The width and height of the viewBox of an `<svg …` tag that sets neither
/// itself.
fn unsized_view_box(tag: &str) -> Option<(f64, f64)> {
    let lower = tag.to_ascii_lowercase();
    let attribute = |name: &str| {
        let at = lower.match_indices(name).find(|(at, _)| lower[..*at].ends_with(char::is_whitespace))?.0;
        let value = lower[at + name.len()..].trim_start().strip_prefix('=')?.trim_start();
        let quote = value.chars().next().filter(|c| *c == '"' || *c == '\'')?;
        value[1..].split(quote).next()
    };
    if attribute("width").is_some() || attribute("height").is_some() {
        return None;
    }
    let numbers: Vec<f64> =
        attribute("viewbox")?.split(|c: char| c.is_whitespace() || c == ',').filter(|n| !n.is_empty()).map(str::parse).collect::<Result<_, _>>().ok()?;
    match numbers[..] {
        [_, _, width, height] if width > 0.0 && height > 0.0 && width.is_finite() && height.is_finite() => Some((width, height)),
        _ => None,
    }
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

/// Where every image is served from, whatever the port.
const IMAGES_PATH: &str = "/v1/images/";

/// The markdown a call's `result` told the model to show its image with, when
/// the call made one.
pub fn shown_with(result: &str) -> Option<&str> {
    let start = result.find("![")?;
    let end = start + result[start..].find(')')? + 1;
    let markdown = &result[start..end];
    (!markdown.contains('\n') && named_in(markdown).is_some_and(is_image_name)).then_some(markdown)
}

/// The image a piece of `markdown` (or an address) names.
fn named_in(markdown: &str) -> Option<&str> {
    let at = markdown.find(IMAGES_PATH)? + IMAGES_PATH.len();
    let name = &markdown[at..];
    Some(&name[..name.find(|c: char| !is_name_char(c)).unwrap_or(name.len())])
}

fn is_name_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.')
}

/// `text` with each image address in it that names no image put right.
///
/// The model is handed an address with a random 36-character name in it and
/// asked to copy it into its answer, and a small one gets a character wrong
/// now and then (`…-01713fa4ddb0` came back as `…-0171-0fa4ddb0`): the answer
/// then shows a broken image though the image is there.  So an address under
/// `/v1/images/` whose name isn't a file in `dir` is taken to mean the image
/// of `made` (what this turn's calls were told to show, see [`shown_with`])
/// it is most like, and is written as that one's.  One that names a real
/// image is left alone, as is everything with nothing made this turn.
pub fn mended(text: &str, made: &[String], dir: &Path) -> String {
    let made: Vec<&str> = made.iter().filter_map(|markdown| named_in(markdown)).collect();
    if made.is_empty() || !text.contains(IMAGES_PATH) {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    while let Some(found) = text[at..].find(IMAGES_PATH) {
        let start = at + found + IMAGES_PATH.len();
        let run = &text[start..];
        let run = &run[..run.find(|c: char| !is_name_char(c)).unwrap_or(run.len())];
        // A full stop after the address is the sentence's.
        let name = run.trim_end_matches('.');
        out.push_str(&text[at..start]);
        at = start + name.len();
        // A name still being written has no `.svg` yet: it is left for when
        // it is whole.
        let wrong = name.ends_with(".svg") && !(is_image_name(name) && dir.join(name).is_file());
        match wrong.then(|| most_like(name, &made)).flatten() {
            Some(right) => out.push_str(right),
            None => out.push_str(name),
        }
    }
    out.push_str(&text[at..]);
    out
}

/// The one of `names` that `name` is a miscopy of: the one it shares the most
/// of its start and end with, the latest made when two are as close.
fn most_like<'a>(name: &str, names: &[&'a str]) -> Option<&'a str> {
    let shared = |other: &str| {
        let start = name.bytes().zip(other.bytes()).take_while(|(a, b)| a == b).count();
        let end = name.bytes().rev().zip(other.bytes().rev()).take_while(|(a, b)| a == b).count();
        start + end
    };
    names.iter().copied().max_by_key(|other| shared(other))
}

/// Whether `text` shows an image the framework serves.
pub fn shows_an_image(text: &str) -> bool {
    text.contains(IMAGES_PATH)
}

/// The pictures a model wrote into its answer (`<svg>…</svg>`, in a code
/// fence or bare) instead of calling the tool, which a small one does however
/// it is told: each `(start, end)` in `text`, its fence included.  One that
/// isn't closed yet isn't there.
fn written_pictures(text: &str) -> Vec<(usize, usize)> {
    let lower = text.to_ascii_lowercase();
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(at) = lower[from..].find("<svg").map(|at| at + from) {
        let Some(close) = lower[at..].find("</svg>").map(|close| at + close + "</svg>".len()) else { break };
        let (mut start, mut end) = (at, close);
        // The fence it sits in, when it is all the fence holds: "```svg".
        let before = text[..at].trim_end();
        let line = before.rfind('\n').map_or(0, |n| n + 1);
        let opener = &before[line..];
        let after = text[close..].trim_start();
        if opener.starts_with("```") && !opener[3..].contains(char::is_whitespace) && after.starts_with("```") {
            start = line;
            end = text.len() - after.len() + 3;
        }
        found.push((start, end));
        from = end;
    }
    found
}

/// How much of an answer still being written can be shown: up to a picture
/// the model is writing into it, or the tail that may be the start of one,
/// which [`drawn`] turns into the image once it is whole.
pub fn showable_end(text: &str) -> usize {
    let lower = text.to_ascii_lowercase();
    let mut end = text.len();
    if let Some(at) = lower.find("<svg") {
        end = at;
        // With the fence that opens it.
        let before = text[..at].trim_end();
        let line = before.rfind('\n').map_or(0, |n| n + 1);
        if before[line..].starts_with("```") {
            end = line;
        }
    } else if let Some(at) = lower.rfind('<').filter(|&at| "<svg".starts_with(&lower[at..])) {
        end = at;
    }
    // The markdown that shows an image goes out whole: half of it is text a
    // client can't draw, so the answer blinks empty until the rest arrives.
    if let Some(at) = text[..end].rfind("![").filter(|&at| !text[at..end].contains(')') && !text[at..end].contains('\n')) {
        end = at;
    } else if text[..end].ends_with('!') {
        end -= 1;
    }
    // A fence whose first line isn't whole may be one: "```sv".
    let shown = &text[..end];
    let line = shown.rfind('\n').map_or(0, |n| n + 1);
    let last = shown[line..].trim_end();
    let rest = last.trim_start_matches('`');
    let ticks = last.len() - rest.len();
    let may_open = match ticks {
        0 => false,
        1 | 2 => rest.is_empty(),
        _ => rest.chars().all(|c| c.is_ascii_alphanumeric()),
    };
    if may_open && (end == text.len() || text[end..].trim_start().to_ascii_lowercase().starts_with("<svg")) {
        return line + (shown[line..].len() - shown[line..].trim_start().len());
    }
    end
}

/// `text` with each picture the model wrote into it kept in `dir` and shown
/// in its place, as the tool would have had it shown.  One that can't be kept
/// is left as written.
pub fn drawn(text: &str, dir: &Path, port: u16) -> String {
    let pictures = written_pictures(text);
    if pictures.is_empty() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for (start, end) in pictures {
        let Some(name) = markup(&text[start..end]).ok().and_then(|svg| save(dir, &svg).ok()) else { continue };
        out.push_str(text[at..start].trim_end());
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&format!("![Image]({})", image_url(&name, port)));
        at = end;
        if !text[at..].trim().is_empty() {
            out.push_str("\n\n");
            at += text[at..].len() - text[at..].trim_start().len();
        }
    }
    out.push_str(&text[at..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const CIRCLE: &str = r#"<svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4"/></svg>"#;

    #[test]
    fn a_call_gives_its_svg_and_title() {
        let (svg, title) = create_args(&json!({"svg": CIRCLE, "title": " A circle "}).to_string()).unwrap();
        assert!(svg.starts_with(r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10" viewBox="0 0 10 10">"#), "{svg}");
        assert!(svg.ends_with("</svg>"));
        assert_eq!(title, "A circle");
        assert_eq!(create_args(&json!({"svg": CIRCLE}).to_string()).unwrap().1, "Image");
        assert!(create_args("{}").unwrap_err().contains("no `svg` given"));
        assert!(create_args("{oops").unwrap_err().contains("aren't valid JSON"));
    }

    #[test]
    fn a_picture_with_no_size_takes_its_view_box() {
        let sized = |tag: &str| markup(&format!("{tag}<path stroke-width=\"2\"/></svg>")).unwrap();
        assert!(sized(r#"<svg viewBox="0 0 400 500" xmlns="http://www.w3.org/2000/svg">"#).starts_with(r#"<svg width="400" height="500" viewBox"#));
        assert!(sized("<svg xmlns='x' viewBox='0,0, 12.5 8'>").starts_with(r#"<svg width="12.5" height="8" "#));
        // One that sets a size keeps it, and one with nothing to go by is left.
        for tag in [
            r#"<svg xmlns="x" viewBox="0 0 400 500" width="100%">"#,
            r#"<svg xmlns="x" viewBox="0 0 400 500" height="50">"#,
            r#"<svg xmlns="x">"#,
            r#"<svg xmlns="x" viewBox="0 0 0 500">"#,
            r#"<svg xmlns="x" viewBox="0 0 wide 500">"#,
            r#"<svg xmlns="x" stroke-width="2">"#,
        ] {
            assert!(sized(tag).starts_with(tag), "{tag}");
        }
    }

    #[test]
    fn a_picture_written_into_the_answer_is_drawn() {
        let dir = tempfile::tempdir().unwrap();
        let shown = |text: &str| drawn(text, dir.path(), 7);
        let image = |text: &str| {
            let at = text.find("![Image](http://127.0.0.1:7/v1/images/").expect(text);
            let name = &text[at + "![Image](http://127.0.0.1:7/v1/images/".len()..][..40];
            assert!(is_image_name(name), "{name}");
            std::fs::read_to_string(dir.path().join(name)).unwrap()
        };

        let fenced = shown(&format!("Here it is.\n\n```svg\n{CIRCLE}\n```\n\nIt is a circle."));
        assert!(fenced.starts_with("Here it is.\n\n![Image](") && fenced.ends_with(")\n\nIt is a circle."), "{fenced}");
        assert!(!fenced.contains("```") && !fenced.contains("<svg"), "{fenced}");
        assert!(image(&fenced).contains("<circle"));

        let bare = shown(&format!("{CIRCLE}\nDone."));
        assert!(bare.starts_with("![Image](") && bare.ends_with(")\n\nDone."), "{bare}");
        let alone = shown(&format!("```xml\n{CIRCLE}\n```"));
        assert!(alone.starts_with("![Image](") && alone.ends_with(')'), "{alone}");

        // Nothing to draw, or not all there: as written.
        for text in ["No picture.", "```svg\n<svg viewBox=\"0 0 1 1\"><rect", "a < b ``` c"] {
            assert_eq!(shown(text), text);
        }
        // A fence that holds more than the picture keeps its fence.
        let mixed = shown(&format!("```html\n<p>hi</p>\n{CIRCLE}\n```"));
        assert!(mixed.starts_with("```html\n<p>hi</p>\n\n![Image]("), "{mixed}");
    }

    #[test]
    fn a_picture_being_written_is_held_back() {
        assert_eq!(showable_end("Here it is."), 11);
        assert_eq!(showable_end("Here it is.\n\n```svg\n<svg viewBox"), 13);
        assert_eq!(showable_end("Here it is.\n\n```"), 13, "may open a picture's fence");
        assert_eq!(showable_end("Here it is.\n\n```sv"), 13);
        assert_eq!(showable_end("Here it is.\n<sv"), 12);
        assert_eq!(showable_end("Here it is.\n<svg"), 12);
        // Code that isn't a picture shows once its fence's first line is whole.
        assert_eq!(showable_end("Run:\n```bash\nls"), 15);
        assert_eq!(showable_end("a < b and `x`"), 13);
        // The image's markdown shows once it is whole.
        assert_eq!(showable_end("Here: ![Image](http://127.0.0.1:1/v1/im"), 6);
        assert_eq!(showable_end("Here: !"), 6);
        assert_eq!(showable_end("Here: ![Image](http://x/a.svg) and"), 34);
        assert_eq!(showable_end("Wow! Really"), 11);
    }

    #[test]
    fn a_models_slips_are_put_right_and_the_rest_sent_back() {
        let fixed = markup(
            "<svg viewBox=\"0 0 10 10\"><text class=\"a b\" x=-45 y=185 fill='#fff'>Models & Tools &amp; a=b &#38; <br/>x</text></svg>",
        )
        .unwrap();
        assert!(fixed.contains(r##"<text class="a b" x="-45" y="185" fill='#fff'>Models &amp; Tools &amp; a=b &#38; <br/>x</text>"##), "{fixed}");
        assert!(well_formed(&fixed).is_ok());

        for broken in [
            "<svg viewBox=\"0 0 10 10\"><g><rect/></svg>",
            "<svg viewBox=\"0 0 10 10\"><text>a < b</text></svg>",
            "<svg viewBox=\"0 0 10 10\"><rect x=\"1\" x=\"2\"/></svg>",
        ] {
            let why = markup(broken).unwrap_err();
            assert!(why.starts_with("Error: the SVG isn't well-formed XML"), "{broken}: {why}");
        }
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
    fn a_miscopied_address_is_put_right() {
        let dir = tempfile::tempdir().unwrap();
        let made: Vec<String> = ["A pencil", "A pen"]
            .iter()
            .map(|title| {
                let result = run(&json!({"svg": CIRCLE, "title": title}).to_string(), dir.path(), 7);
                shown_with(&result).expect(&result).to_string()
            })
            .collect();
        let name = |markdown: &str| named_in(markdown).unwrap().to_string();
        let (pencil, pen) = (name(&made[0]), name(&made[1]));
        assert!(made[0].starts_with("![A pencil](http://127.0.0.1:7/v1/images/") && is_image_name(&pencil), "{made:?}");
        let fix = |text: &str| mended(text, &made, dir.path());

        // As Qwen3.5 4B copied one: a hyphen where a character was.
        let wrong = format!("{}-{}", &pencil[..28], &pencil[29..]);
        assert_ne!(wrong, pencil);
        let answer = format!("![Image](http://127.0.0.1:7/v1/images/{wrong})\n\nHere is a pencil.");
        assert_eq!(fix(&answer), answer.replace(&wrong, &pencil));
        // The one it is most like, of the two made.
        let wrong = format!("{}zz{}", &pen[..30], &pen[32..]);
        assert_eq!(fix(&format!("See http://127.0.0.1:7/v1/images/{wrong}.")), format!("See http://127.0.0.1:7/v1/images/{pen}."));

        // What names an image is left as it is: one made this turn, and one
        // kept from an earlier turn.
        let earlier = save(dir.path(), CIRCLE).unwrap();
        for text in [made[0].clone(), format!("![Before](http://127.0.0.1:7/v1/images/{earlier}) and {}", made[1])] {
            assert_eq!(fix(&text), text);
        }
        // A name not whole yet waits, and with nothing made nothing is touched.
        let partial = format!("![Image](http://127.0.0.1:7/v1/images/{}", &pencil[..20]);
        assert_eq!(fix(&partial), partial);
        assert_eq!(mended(&answer, &[], dir.path()), answer);

        // A result that made no image names none.
        assert_eq!(shown_with("The image couldn't be made: there is no `svg` given."), None);
        assert!(shows_an_image(&made[0]) && !shows_an_image("Here is a pencil."));
    }

    #[test]
    fn the_model_is_told_it_can_draw() {
        assert!(guidance(&[IMAGE_CREATE.to_string()]).unwrap().starts_with("IMAGES: You can make images."));
        assert_eq!(guidance(&["web_search".to_string()]), None);
        assert_eq!(describe(r#"{"title": "the login flow"}"#), "Drawing the login flow");
        assert_eq!(describe("{oops"), "Drawing an image");
    }
}
