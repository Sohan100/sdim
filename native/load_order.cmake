# Puts the code that a new process runs next to each other in the extension.
#
# The extension has 26 MB of code, most of it kernels for one instruction set or one number type. Loading it runs
# about 0.3 MB, one small function per source, and a first call about as much. The linker keeps the order of the
# sources, so this code is spread over the whole file, and Linux maps 64 KiB around every page that is touched. A
# process that only loads the extension then holds 6 MB of it. With the order made here it holds less than 1 MB.
# Only the order of the functions changes. No instruction does.
#
# The order is a linker script that adds one output section before .text and keeps the linker's own script for the
# rest (INSERT). GNU ld and lld have that. With any other linker, on macOS and on Windows nothing changes.
if(NOT UNIX OR APPLE OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  return()
endif()

# "FrameForward::write_out" to a pattern for its mangled name, with any template arguments of the class. A function marked
# hot (first_call_place.hpp) has its section under .text.hot.
function(sdim_section_pattern name out)
  string(REPLACE "::" ";" parts "${name}")
  list(LENGTH parts count)
  list(GET parts -1 last)
  set(end "[EI]*")
  if(count GREATER 1)
    list(GET parts -2 owner)
    if(last STREQUAL owner)           # a constructor
      list(REMOVE_AT parts -1)
      set(end "C[12]*")
    elseif(last MATCHES "^~")         # a destructor
      list(REMOVE_AT parts -1)
      set(end "D[12]*")
    endif()
  endif()
  set(pattern "_Z")
  foreach(part IN LISTS parts)
    string(LENGTH "${part}" size)
    string(APPEND pattern "*${size}${part}")
  endforeach()
  set(${out} ".text.${pattern}${end} .text.hot.${pattern}${end}" PARENT_SCOPE)
endfunction()

set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/load_order.txt")
foreach(place IN ITEMS read circuit shot text rest)
  set(sdim_order_${place} "")
endforeach()
file(STRINGS "${CMAKE_CURRENT_LIST_DIR}/load_order.txt" sdim_lines REGEX "^[^#]")
foreach(line IN LISTS sdim_lines)
  if(line MATCHES "^@(.*)")
    set(place "${CMAKE_MATCH_1}")
    continue()
  endif()
  string(REGEX MATCHALL "[^ ]+" names "${line}")
  foreach(name IN LISTS names)
    sdim_section_pattern("${name}" pattern)
    string(APPEND sdim_order_${place} "    *(${pattern})\n")
  endforeach()
endforeach()

# First what runs while the extension loads (nanobind itself, the module, the functions that bind its parts and small
# helpers of the standard library) with the names for a text, for a circuit and for a shot in between, each with the
# functions that nanobind makes to call them. Then those for a shot of a circuit from a text, for an error model, the
# other names of the list and the rest of nanobind.
set(SDIM_LOAD_ORDER "${CMAKE_CURRENT_BINARY_DIR}/load_order.ld")
file(CONFIGURE OUTPUT "${SDIM_LOAD_ORDER}" @ONLY CONTENT "SECTIONS
{
  .text.load :
  {
    *libnanobind*:*(.text .text.*)
    *(.text.PyInit_* .text._Z*nanobind__native_exec*)
@sdim_order_read@    *(.text._ZN8nanobind6detail9wrap_moveIN11sdim_native12_GLOBAL__N_16HandleE* .text._ZSt16__introsort_loopIN9__gnu_cxx17__normal_iteratorIPiSt6vectorIiSaIiEEEEl*)
    *(.text._ZN*[0-9]bind_*module_E .text._ZL*[0-9]bind_*module_E .text._Z*[0-9]register_*module_E)
@sdim_order_circuit@    *(.text._ZN8nanobind6objectaSERKS0_* .text._ZZN8nanobind6detail11func_createILb0ELb1ERPFvNS_4dictEE* .text._ZZN8nanobind6detail11func_createILb0ELb1ERPFvNS_6handleES?_E*)
    *(.text._ZN11sdim_native12_GLOBAL__N_1*[0-9]bind_* .text._ZZN11sdim_native16bind_qubit_sweep* .text._ZZN11sdim_native17bind_frame_kernel*)
@sdim_order_shot@    *(.text._ZZN8nanobind6detail11func_createI*16bind_tableau_run* .text._ZZN8nanobind6detail11func_createI*11FlatRecords* .text._ZN8nanobind6detail*11FlatRecords*)
    *(.text._ZN8nanobind7module_3def* .text._ZNK8nanobind6detail3apiI*8str_attr* .text._ZN8nanobind6detail8accessorI*8str_attr*)
    *(.text.Py_XDECREF* .text._Z*10Py_XDECREF*)
    *(.text._ZNSt6vectorINSt7__cxx1112basic_string* .text._Z*12ScratchLease* .text._Z*10SlotOffset*)
    *(.text._ZNSt6vectorI[a-z]SaI[a-z]E* .text._ZNKSt6vectorI[a-z]SaI[a-z]E* .text._ZNSt7__cxx1112basic_string*)
    *(.text._ZN8nanobind10make_tuple* .text._ZN*6ColumnI*C[12]* .text._ZN8nanobind6detail11type_casterINS_7ndarrayIJK[lb]NS0_5shapeIJLln1EEEENS_8c_contig*from_python*)
    *(.text._ZZN8nanobind6detail11func_createILb0ELb1ERPFNS_6objectENS_6handleEES2_* .text._ZZN8nanobind6detail11func_createILb0ELb1ERPFNS_6objectENS_6handleElS3_lS3_lddd*)
    *(.text._ZN*5DenseINS0_4BitsENS0_8FlatRowsIS2_EEE* .text._ZN*8run_withINS0_4BitsEE* .text._ZN*4RowsINS0_4BitsEE*)
    *(.text._ZN*12RepeatedRows* .text._ZNK*12RepeatedRows* .text._ZN*11SymbolPanel* .text._ZNK*11SymbolPanel*)
    *(.text._ZN8nanobind6detail*11CoreRecordsEEEvPv* .text._ZN8nanobind6detail*10RecordRowsEEEvPv* .text._ZN8nanobind6detail*10SmallCallsEEEvPv* .text._ZN8nanobind6detail*11RecordCallsEEEvPv* .text._ZN8nanobind6detail*12FrameForwardEEEvPv* .text._ZN8nanobind6detail*14PlannedRecordsEEEvPv* .text._ZN8nanobind6detail*6HandleEEEvPv* .text._ZN8nanobind6detail9cast_implILb1ElE*)
    *(.text._ZN8nanobind6detail11type_casterINS_7ndarrayIJKdNS0_5shapeIJLln1EEEE*from_python* .text._ZN8nanobind6detail11type_casterINS_7ndarrayIJKlNS0_5shapeIJLln1ELln1EEEE*from_python* .text._ZN8nanobind6detail11type_casterINSt7__cxx1112basic_string*)
    *(.text._ZNSt14__shared_count* .text._ZNSt16_Sp_counted_base* .text._ZNSt23_Sp_counted_ptr_inplaceIN11sdim_native11CircuitCore* .text._ZNSt23_Sp_counted_ptr_inplaceIN11sdim_native12frame_detail8FillJump* .text._ZNSt23_Sp_counted_ptr_inplaceIN11sdim_native7FlatOps* .text._ZNSt23_Sp_counted_ptr_inplaceISt6vectorIl*)
    *(.text._ZNSt6vectorIN11sdim_native*[0-9]Gate[PR]* .text._ZNSt6vectorIN11sdim_native*[0-9]sum_texts4Term* .text._ZNSt6vectorIN11sdim_native18UnreadPartsBuilder*)
    *(.text._ZNSt6vectorIN8nanobind6object* .text._ZNSt6vectorISt4pairImm* .text._ZNSt8_Rb_treeISt4pairIiiE* .text._ZN*7CircuitaS*)
    *(.text._ZSt16__introsort_loopIN9__gnu_cxx17__normal_iteratorIPm*_Iter_less_iter* .text._ZSt16__introsort_loopIN9__gnu_cxx17__normal_iteratorIPSt4pairIij*)
@sdim_order_text@    *(.text._ZN*6SearchINS0_4BitsEE* .text._ZNK*6SearchINS0_4BitsEE*)
@sdim_order_rest@    *(.text._ZZN8nanobind6detail11func_create*)
  }
}
INSERT BEFORE .text;
")

include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_FLAGS "-ffunction-sections -fPIC")
# The check links a program, so the flags of a module, which can name another linker, are added by hand.
string(TOUPPER "${CMAKE_BUILD_TYPE}" sdim_build_type)
separate_arguments(sdim_module_flags NATIVE_COMMAND
                   "${CMAKE_MODULE_LINKER_FLAGS} ${CMAKE_MODULE_LINKER_FLAGS_${sdim_build_type}}")
set(CMAKE_REQUIRED_LINK_OPTIONS ${sdim_module_flags} "-shared" "-Wl,--gc-sections" "-Wl,-T,${SDIM_LOAD_ORDER}")
check_cxx_source_compiles("__attribute__((visibility(\"default\"))) int sdim_check(int x) { return x + 1; }" SDIM_LINKER_ORDERS)
unset(CMAKE_REQUIRED_FLAGS)
unset(CMAKE_REQUIRED_LINK_OPTIONS)
if(SDIM_LINKER_ORDERS)
  target_compile_options(_native PRIVATE -ffunction-sections)
  target_link_options(_native PRIVATE "LINKER:-T,${SDIM_LOAD_ORDER}")
  set_target_properties(_native PROPERTIES LINK_DEPENDS "${SDIM_LOAD_ORDER}")
endif()
