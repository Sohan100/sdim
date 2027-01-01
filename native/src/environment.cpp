// environment_variable on Windows. It has a file of its own because windows.h defines many short names as macros.
#include "environment.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

namespace sdim_native {

const char* environment_variable(const char* name, VariableRoom& room) {
    // Both lengths are of a text that ends with a zero, which they count.
    const int letters = MultiByteToWideChar(CP_UTF8, 0, name, -1, nullptr, 0);
    if (letters <= 0) return nullptr;
    std::wstring wide_name(static_cast<size_t>(letters), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, name, -1, wide_name.data(), letters);

    std::wstring wide(64, L'\0');
    for (;;) {
        // The result is 0 both for an empty variable and for none, and only an error sets the code.
        SetLastError(ERROR_SUCCESS);
        const DWORD size = GetEnvironmentVariableW(wide_name.c_str(), wide.data(), static_cast<DWORD>(wide.size()));
        if (size == 0 && GetLastError() != ERROR_SUCCESS) return nullptr;
        if (size < wide.size()) break;
        wide.resize(size);      // what the text needs. Another thread can set a longer one before the next try
    }
    const int bytes = WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, nullptr, 0, nullptr, nullptr);
    room.assign(static_cast<size_t>(bytes > 0 ? bytes : 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wide.c_str(), -1, room.data(), bytes, nullptr, nullptr);
    return room.c_str();
}

}  // namespace sdim_native
#endif
