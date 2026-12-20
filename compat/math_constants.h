#pragma once
#include <hip/hip_math_constants.h>
#ifndef CUDART_INF_F
#define CUDART_INF_F __builtin_inff()
#endif
#ifndef CUDART_NAN_F
#define CUDART_NAN_F __builtin_nanf("")
#endif
