// SPDX-License-Identifier: AGPL-3.0-or-later

mod ffi;

use ffi::{SafeContext, SafeModel};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::Mutex;
use tauri::{Manager, State};

struct AppState {
    active_model: Mutex<Option<SafeModel>>,
    rules_dir: String,
}

#[derive(Serialize)]
struct InspectBundle {
    model: serde_json::Value,
    graph: serde_json::Value,
}

fn resolve_rules_dir(app: &tauri::AppHandle) -> String {
    if let Ok(res_dir) = app.path().resource_dir() {
        let bundled = res_dir.join("rules");
        if bundled.exists() {
            return bundled.to_string_lossy().into_owned();
        }
    }
    let dev_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|p| p.join("rules"))
        .unwrap_or_else(|| PathBuf::from("rules"));
    dev_path.to_string_lossy().into_owned()
}

#[tauri::command]
fn open_local_model(
    path: String,
    state: State<'_, AppState>,
) -> Result<InspectBundle, String> {
    let mut ctx = SafeContext::new()?;
    let model = SafeModel::open_local(&mut ctx, &path)?;
    let model_json = model.to_json()?;
    let graph_json = model.reconstruct_graph_json(&state.rules_dir)?;

    let bundle = InspectBundle {
        model: serde_json::from_str(&model_json).map_err(|e| e.to_string())?,
        graph: serde_json::from_str(&graph_json).map_err(|e| e.to_string())?,
    };
    *state.active_model.lock().map_err(|_| "State lock poisoned")? = Some(model);
    Ok(bundle)
}

#[tauri::command]
fn open_hf_repo(
    repo_or_url: String,
    hf_token: Option<String>,
    state: State<'_, AppState>,
) -> Result<InspectBundle, String> {
    let mut ctx = SafeContext::new()?;
    let model = SafeModel::open_hf(&mut ctx, &repo_or_url, hf_token.as_deref())?;
    let model_json = model.to_json()?;
    let graph_json = model.reconstruct_graph_json(&state.rules_dir)?;

    let bundle = InspectBundle {
        model: serde_json::from_str(&model_json).map_err(|e| e.to_string())?,
        graph: serde_json::from_str(&graph_json).map_err(|e| e.to_string())?,
    };
    *state.active_model.lock().map_err(|_| "State lock poisoned")? = Some(model);
    Ok(bundle)
}

#[tauri::command]
fn estimate_memory(
    context_length: u64,
    batch_size: u64,
    kv_cache_dtype: String,
    state_dtype: String,
    state: State<'_, AppState>,
) -> Result<serde_json::Value, String> {
    let guard = state.active_model.lock().map_err(|_| "State lock poisoned")?;
    let model = guard.as_ref().ok_or("No model is currently loaded")?;
    let json = model.estimate_memory_json(
        &state.rules_dir,
        context_length,
        batch_size,
        &kv_cache_dtype,
        &state_dtype,
    )?;
    serde_json::from_str(&json).map_err(|e| e.to_string())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            let rules_dir = resolve_rules_dir(app.handle());
            app.manage(AppState {
                active_model: Mutex::new(None),
                rules_dir,
            });
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            open_local_model,
            open_hf_repo,
            estimate_memory
        ])
        .run(tauri::generate_context!())
        .expect("error while running ModelViz Tauri application");
}
