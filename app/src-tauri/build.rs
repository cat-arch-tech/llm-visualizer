// SPDX-License-Identifier: AGPL-3.0-or-later

use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let repo_root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("Failed locating ModelViz repository root");

    // Link against the CMake-built libmodelviz shared library (modelviz.lib/.dll on Windows,
    // libmodelviz.so on Linux/Android, libmodelviz.dylib on macOS).
    let search_candidates = [
        repo_root.join("build").join("windows-x64").join("Release"),
        repo_root.join("build").join("windows-x64").join("Debug"),
        repo_root.join("build").join("linux-x64"),
        repo_root.join("build").join("macos-arm64"),
        repo_root.join("build").join("android-arm64"),
    ];

    for dir in &search_candidates {
        if dir.exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
    }
    println!("cargo:rustc-link-lib=dylib=modelviz");
    println!(
        "cargo:rerun-if-changed={}",
        repo_root.join("include").join("modelviz.h").display()
    );

    tauri_build::build();
}
