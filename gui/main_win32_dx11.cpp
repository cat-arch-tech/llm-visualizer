// SPDX-License-Identifier: AGPL-3.0-or-later

// Native Windows 11 Win32 + DirectX 11 Host for ModelViz GUI.
// All UI rendering logic lives in portable C++20 `gui/ui_app.cpp`; macOS (Metal)
// and Linux (OpenGL/Vulkan) only swap this thin platform host.

#include "ui_app.hpp"

#include "imgui.h"
#include "imgui_impl_dx11.h"
#include "imgui_impl_win32.h"

#include <windows.h>
#include <d3d11.h>
#include <shellapi.h>
#include <shobjidl.h>
#include <filesystem>
#include <string>

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(
    HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam
);

namespace {

ID3D11Device* g_pd3dDevice = nullptr;
ID3D11DeviceContext* g_pd3dDeviceContext = nullptr;
IDXGISwapChain* g_pSwapChain = nullptr;
ID3D11RenderTargetView* g_mainRenderTargetView = nullptr;
bool g_swapChainOccluded = false;
UINT g_resizeWidth = 0;
UINT g_resizeHeight = 0;
mv::gui::ModelVizUiApp* g_app = nullptr;

std::string wide_to_utf8(const wchar_t* wstr) {
    if (!wstr || wstr[0] == L'\0') return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string out(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), n - 1, nullptr, nullptr);
    return out;
}

std::optional<std::string> win32_pick_dialog(HWND owner, bool pick_folder) {
    IFileOpenDialog* dialog = nullptr;
    HRESULT hr = CoCreateInstance(
        CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_IFileOpenDialog,
        reinterpret_cast<void**>(&dialog)
    );
    if (FAILED(hr) || !dialog) return std::nullopt;

    DWORD opts = 0;
    dialog->GetOptions(&opts);
    if (pick_folder) {
        dialog->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM);
        dialog->SetTitle(L"Select Model Directory (SafeTensors + config.json)");
    } else {
        dialog->SetOptions(opts | FOS_FORCEFILESYSTEM | FOS_FILEMUSTEXIST);
        dialog->SetTitle(L"Open ML Model (.gguf, .safetensors, index.json)");
        const COMDLG_FILTERSPEC filters[] = {
            {L"ML Models (*.gguf;*.safetensors;*.json)", L"*.gguf;*.safetensors;*.json"},
            {L"All Files (*.*)", L"*.*"}
        };
        dialog->SetFileTypes(2, filters);
    }

    std::optional<std::string> result;
    if (SUCCEEDED(dialog->Show(owner))) {
        IShellItem* item = nullptr;
        if (SUCCEEDED(dialog->GetResult(&item)) && item) {
            PWSTR wpath = nullptr;
            if (SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &wpath)) && wpath) {
                result = wide_to_utf8(wpath);
                CoTaskMemFree(wpath);
            }
            item->Release();
        }
    }
    dialog->Release();
    return result;
}

std::string resolve_rules_dir_win32() {
    std::wstring exe_buf(32768, L'\0');
    const DWORD len = GetModuleFileNameW(nullptr, exe_buf.data(), static_cast<DWORD>(exe_buf.size()));
    exe_buf.resize(len);
    std::filesystem::path exe_dir = std::filesystem::path(exe_buf).parent_path();
    const std::filesystem::path candidates[] = {
        exe_dir / "rules",
        exe_dir.parent_path().parent_path().parent_path() / "rules",
        std::filesystem::current_path() / "rules",
    };
    for (const auto& c : candidates) {
        std::error_code ec;
        if (std::filesystem::is_directory(c, ec)) {
            const auto u8 = c.u8string();
            return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
        }
    }
    return "rules";
}

void create_render_target() {
    ID3D11Texture2D* back_buffer = nullptr;
    g_pSwapChain->GetBuffer(0, IID_PPV_ARGS(&back_buffer));
    if (back_buffer) {
        g_pd3dDevice->CreateRenderTargetView(back_buffer, nullptr, &g_mainRenderTargetView);
        back_buffer->Release();
    }
}

void cleanup_render_target() {
    if (g_mainRenderTargetView) {
        g_mainRenderTargetView->Release();
        g_mainRenderTargetView = nullptr;
    }
}

bool create_device_d3d(HWND hWnd) {
    DXGI_SWAP_CHAIN_DESC sd{};
    sd.BufferCount = 2;
    sd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sd.BufferDesc.RefreshRate.Numerator = 60;
    sd.BufferDesc.RefreshRate.Denominator = 1;
    sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.OutputWindow = hWnd;
    sd.SampleDesc.Count = 1;
    sd.Windowed = TRUE;
    sd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;

    D3D_FEATURE_LEVEL feature_level;
    const D3D_FEATURE_LEVEL levels[2] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
    HRESULT hr = D3D11CreateDeviceAndSwapChain(
        nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, levels, 2,
        D3D11_SDK_VERSION, &sd, &g_pSwapChain, &g_pd3dDevice, &feature_level, &g_pd3dDeviceContext
    );
    if (hr == DXGI_ERROR_UNSUPPORTED) {
        hr = D3D11CreateDeviceAndSwapChain(
            nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, levels, 2,
            D3D11_SDK_VERSION, &sd, &g_pSwapChain, &g_pd3dDevice, &feature_level, &g_pd3dDeviceContext
        );
    }
    if (FAILED(hr)) return false;
    create_render_target();
    return true;
}

void cleanup_device_d3d() {
    cleanup_render_target();
    if (g_pSwapChain) { g_pSwapChain->Release(); g_pSwapChain = nullptr; }
    if (g_pd3dDeviceContext) { g_pd3dDeviceContext->Release(); g_pd3dDeviceContext = nullptr; }
    if (g_pd3dDevice) { g_pd3dDevice->Release(); g_pd3dDevice = nullptr; }
}

LRESULT WINAPI WndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    if (ImGui_ImplWin32_WndProcHandler(hWnd, msg, wParam, lParam)) {
        return true;
    }
    switch (msg) {
        case WM_SIZE:
            if (wParam == SIZE_MINIMIZED) return 0;
            g_resizeWidth = static_cast<UINT>(LOWORD(lParam));
            g_resizeHeight = static_cast<UINT>(HIWORD(lParam));
            return 0;
        case WM_DROPFILES: {
            HDROP drop = reinterpret_cast<HDROP>(wParam);
            const UINT needed = DragQueryFileW(drop, 0, nullptr, 0);
            if (needed > 0 && g_app != nullptr) {
                std::wstring dropped(needed + 1, L'\0');
                if (DragQueryFileW(drop, 0, dropped.data(), needed + 1) > 0) {
                    g_app->open_local_async(wide_to_utf8(dropped.c_str()));
                }
            }
            DragFinish(drop);
            return 0;
        }
        case WM_SYSCOMMAND:
            if ((wParam & 0xfff0) == SC_KEYMENU) return 0;
            break;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hWnd, msg, wParam, lParam);
}

} // namespace

int WINAPI wWinMain(HINSTANCE hInstance, HINSTANCE, PWSTR lpCmdLine, int nCmdShow) {
    ImGui_ImplWin32_EnableDpiAwareness();
    (void)CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);

    WNDCLASSEXW wc{};
    wc.cbSize = sizeof(wc);
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.lpszClassName = L"ModelVizNativeWindow";
    RegisterClassExW(&wc);

    HWND hwnd = CreateWindowW(
        wc.lpszClassName,
        L"ModelViz — Native ML Model Visualizer (Windows DX11)",
        WS_OVERLAPPEDWINDOW,
        100, 80, 1440, 880,
        nullptr, nullptr, wc.hInstance, nullptr
    );
    DragAcceptFiles(hwnd, TRUE);

    if (!create_device_d3d(hwnd)) {
        cleanup_device_d3d();
        UnregisterClassW(wc.lpszClassName, wc.hInstance);
        CoUninitialize();
        return 1;
    }

    ShowWindow(hwnd, nCmdShow);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.IniFilename = nullptr; // Keep local-first zero-clutter behavior

    // Load crisp Windows Segoe UI font if available
    wchar_t* sys_root = nullptr;
    size_t sys_len = 0;
    std::filesystem::path font_path = "C:\\Windows\\Fonts\\segoeui.ttf";
    if (_wdupenv_s(&sys_root, &sys_len, L"SystemRoot") == 0 && sys_root != nullptr) {
        font_path = std::filesystem::path(sys_root) / "Fonts" / "segoeui.ttf";
        std::free(sys_root);
    }
    if (std::filesystem::exists(font_path)) {
        const auto u8f = font_path.u8string();
        const std::string font_u8(reinterpret_cast<const char*>(u8f.data()), u8f.size());
        io.Fonts->AddFontFromFileTTF(font_u8.c_str(), 17.0f);
    }

    mv::gui::ModelVizUiApp::apply_theme(mv::gui::UiTheme::Light);
    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX11_Init(g_pd3dDevice, g_pd3dDeviceContext);

    mv::gui::UiPlatformCallbacks cbs;
    cbs.pick_file_utf8 = [hwnd]() { return win32_pick_dialog(hwnd, false); };
    cbs.pick_folder_utf8 = [hwnd]() { return win32_pick_dialog(hwnd, true); };
    cbs.rules_dir_utf8 = resolve_rules_dir_win32();

    mv::gui::ModelVizUiApp app(std::move(cbs));
    g_app = &app;

    // If a file path was passed on the command line (e.g. "Open With" or drag onto .exe)
    if (lpCmdLine != nullptr && lpCmdLine[0] != L'\0') {
        std::string arg = wide_to_utf8(lpCmdLine);
        if (arg.size() >= 2 && arg.front() == '"' && arg.back() == '"') {
            arg = arg.substr(1, arg.size() - 2);
        }
        if (!arg.empty()) {
            app.open_local_async(arg);
        }
    }

    bool done = false;
    float clear_color[4] = {0.953f, 0.965f, 0.984f, 1.0f};

    while (!done) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0U, 0U, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
        }
        if (done) break;

        if ((g_swapChainOccluded &&
             g_pSwapChain->Present(0, DXGI_PRESENT_TEST) == DXGI_STATUS_OCCLUDED) ||
            IsIconic(hwnd)) {
            Sleep(10);
            continue;
        }
        g_swapChainOccluded = false;

        if (g_resizeWidth != 0 && g_resizeHeight != 0) {
            cleanup_render_target();
            g_pSwapChain->ResizeBuffers(0, g_resizeWidth, g_resizeHeight, DXGI_FORMAT_UNKNOWN, 0);
            g_resizeWidth = 0;
            g_resizeHeight = 0;
            create_render_target();
        }

        ImGui_ImplDX11_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();

        app.render_frame();
        app.get_clear_color(clear_color);

        ImGui::Render();
        g_pd3dDeviceContext->OMSetRenderTargets(1, &g_mainRenderTargetView, nullptr);
        g_pd3dDeviceContext->ClearRenderTargetView(g_mainRenderTargetView, clear_color);
        ImGui_ImplDX11_RenderDrawData(ImGui::GetDrawData());
        const HRESULT phr = g_pSwapChain->Present(1, 0); // VSync
        g_swapChainOccluded = (phr == DXGI_STATUS_OCCLUDED);
    }

    g_app = nullptr;
    ImGui_ImplDX11_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImGui::DestroyContext();
    cleanup_device_d3d();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, wc.hInstance);
    CoUninitialize();
    return 0;
}
