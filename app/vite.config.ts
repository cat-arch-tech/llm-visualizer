// SPDX-License-Identifier: AGPL-3.0-or-later

import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import { execFile } from "node:child_process";
import path from "node:path";
import fs from "node:fs";

// Optional local-only dev bridge so `npm run dev` can invoke the native MSVC `modelviz-cli.exe`
// directly on Windows 11 when previewing in a browser outside Tauri.
function modelvizDevBridgePlugin(): Plugin {
  const repoRoot = path.resolve(__dirname, "..");
  const rulesDir = path.join(repoRoot, "rules");
  const cliCandidates = [
    path.join(repoRoot, "build", "windows-x64", "Release", "modelviz-cli.exe"),
    path.join(repoRoot, "build", "windows-x64", "Debug", "modelviz-cli.exe"),
    path.join(repoRoot, "build", "linux-x64", "modelviz-cli"),
    path.join(repoRoot, "build", "macos-arm64", "modelviz-cli"),
  ];

  const findCli = () => cliCandidates.find((p) => fs.existsSync(p)) ?? null;

  const runCli = (args: string[]): Promise<string> =>
    new Promise((resolve, reject) => {
      const bin = findCli();
      if (!bin) {
        reject(new Error("modelviz-cli binary not found. Build Phase 1/2 with CMake first."));
        return;
      }
      execFile(bin, args, { maxBuffer: 64 * 1024 * 1024 }, (err, stdout, stderr) => {
        if (err) {
          reject(new Error(stderr?.trim() || err.message));
          return;
        }
        resolve(stdout);
      });
    });

  return {
    name: "modelviz-dev-bridge",
    configureServer(server) {
      server.middlewares.use("/api/inspect", (req, res) => {
        if (req.method !== "POST") {
          res.statusCode = 405;
          res.end();
          return;
        }
        let body = "";
        req.on("data", (chunk) => {
          body += chunk;
        });
        req.on("end", async () => {
          try {
            const payload = JSON.parse(body) as {
              target: string;
              mode: "local" | "hf";
              hfToken?: string;
            };
            const baseArgs = [payload.target];
            if (payload.mode === "hf") {
              baseArgs.push("--hf");
              if (payload.hfToken) {
                baseArgs.push("--hf-token", payload.hfToken);
              }
            }
            const [modelJson, graphJson] = await Promise.all([
              runCli([...baseArgs, "--compact-json"]),
              runCli([...baseArgs, "--graph", "--compact-json", "--rules-dir", rulesDir]),
            ]);
            res.setHeader("Content-Type", "application/json");
            res.end(
              JSON.stringify({
                model: JSON.parse(modelJson),
                graph: JSON.parse(graphJson),
              })
            );
          } catch (e) {
            res.statusCode = 400;
            res.setHeader("Content-Type", "application/json");
            res.end(JSON.stringify({ error: e instanceof Error ? e.message : String(e) }));
          }
        });
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), modelvizDevBridgePlugin()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
  },
});
