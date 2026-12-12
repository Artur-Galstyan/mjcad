use std::{alloc::Global, error::Error, process::Child, sync::Mutex};

use tauri::Manager;

// Learn more about Tauri commands at https://tauri.app/develop/calling-rust/
#[tauri::command]
fn greet(name: &str) -> String {
    format!("Hello, {}! You've been greeted from Rust!", name)
}

struct AppState {
    mcp_server: Mutex<Option<Child>>,
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() -> Result<(), Box<dyn Error>> {
    tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![greet])
        .setup(setup_app)
        .build(tauri::generate_context!())?
        .run(|app, event| {
            let binding = app.state::<AppState>();
            let Ok(mut mcp_lock) = binding.mcp_server.lock() else {
                return;
            };
            if let tauri::RunEvent::Exit = event
                && let Some(child) = mcp_lock.as_mut()
            {
                child.kill().ok();
            }
        });

    Ok(())
}

fn setup_app(app: &mut tauri::App) -> Result<(), Box<dyn Error + 'static, Global>> {
    let mcp_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../mjcad_python/.venv/bin/mjcad"
    );
    let child = std::process::Command::new(mcp_path)
        .spawn()
        .map_err(|e| Box::new(e) as Box<dyn Error + 'static, Global>)?;
    app.manage(AppState {
        mcp_server: Mutex::new(Some(child)),
    });
    Ok(())
}
