// A throwaway extension, not part of sdim: makes result objects from one slot's values in C.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

static PyObject *names[4];

// extend(cls, qudit, deterministic, values: list, out: list): what
// out.extend(map(cls, repeat(qudit), repeat(deterministic), values)) does, without calling __init__.
static PyObject *extend(PyObject *self, PyObject *const *args, Py_ssize_t nargs) {
    if (nargs != 5 || !PyType_Check(args[0]) || !PyList_Check(args[3]) || !PyList_Check(args[4])) {
        PyErr_SetString(PyExc_TypeError, "extend(cls, qudit, deterministic, values, out)");
        return NULL;
    }
    PyTypeObject *cls = (PyTypeObject *)args[0];
    Py_ssize_t count = PyList_GET_SIZE(args[3]);
    PyObject *made = PyList_New(count);
    if (!made) return NULL;
    for (Py_ssize_t i = 0; i < count; i++) {
        PyObject *result = cls->tp_alloc(cls, 0);
        if (!result) goto fail;
        PyList_SET_ITEM(made, i, result);
        if (PyObject_GenericSetAttr(result, names[0], args[1]) ||
            PyObject_GenericSetAttr(result, names[1], args[2]) ||
            PyObject_GenericSetAttr(result, names[2], PyList_GET_ITEM(args[3], i)) ||
            PyObject_GenericSetAttr(result, names[3], Py_None))
            goto fail;
    }
    if (PyList_SetSlice(args[4], PyList_GET_SIZE(args[4]), PyList_GET_SIZE(args[4]), made)) goto fail;
    Py_DECREF(made);
    Py_RETURN_NONE;
fail:
    Py_DECREF(made);
    return NULL;
}

static PyMethodDef methods[] = {{"extend", (PyCFunction)extend, METH_FASTCALL, NULL}, {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "maker", NULL, -1, methods};

PyMODINIT_FUNC PyInit_maker(void) {
    const char *text[4] = {"qudit_index", "deterministic", "measurement_value", "stabilizer_tableau"};
    for (int i = 0; i < 4; i++) names[i] = PyUnicode_InternFromString(text[i]);
    return PyModule_Create(&module);
}
