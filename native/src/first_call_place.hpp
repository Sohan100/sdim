// SDIM_FIRST_CALL marks a function that the first measurement samples in a new process run. Private.
//
// A new process maps the library's code from the page cache 64 KB at a time, when a call first gets there. With these functions all over
// the library that took a tenth of the first call for a small circuit. The compiler puts marked functions into a section of their own,
// which the linker keeps in one place. Nothing depends on it, so a compiler without the attribute does without.
#pragma once

#if (defined(__GNUC__) || defined(__clang__)) && defined(__ELF__)
#define SDIM_FIRST_CALL __attribute__((hot))
#else
#define SDIM_FIRST_CALL
#endif
