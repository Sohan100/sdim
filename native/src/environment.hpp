// The one place where the extension reads a variable of the process's environment.
#pragma once

#include <cstdlib>
#include <string>

namespace sdim_native {

// The text of the variable, or null if the environment has no such variable. `room` may hold the text, so it has to live as long as the
// text is used. What os.environ has set or taken away since the extension was loaded counts too. Call it with the GIL, which
// os.environ holds while it changes the environment.
//
// On Windows the extension has a C runtime of its own (see CMakeLists.txt), whose getenv reads a copy of the environment made when the
// extension was loaded. So the system is asked there. It keeps no empty variable that os.environ sets, and the text is null for it.
#ifdef _WIN32
using VariableRoom = std::string;
const char* environment_variable(const char* name, VariableRoom& room);
#else
struct VariableRoom {};
inline const char* environment_variable(const char* name, VariableRoom&) { return std::getenv(name); }
#endif

}  // namespace sdim_native
