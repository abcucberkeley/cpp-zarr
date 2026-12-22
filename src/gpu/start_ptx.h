// The kernel growForStart (gpucommon.cpp) loads before nvCOMP's zstd decompressor starts in a context: written by hand, a
// kernel that calls vprintf, never launched. Its load alone makes the driver enlarge the memory it keeps for the context's
// kernels by what that start enlarges it by (0.445 to 0.459 MiB a multiprocessor; the call to a function the driver gives
// is what does it), after which the start itself takes nothing more. The driver compiles the PTX for whatever GPU it runs on.
#ifndef CPPZARR_START_PTX_H
#define CPPZARR_START_PTX_H
static const char* const cppzarrStartPtx = R"CZPTX(
.version 7.0
.target sm_70
.address_size 64

.extern .func (.param .b32 func_retval0) vprintf (.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);
.global .align 1 .b8 cz_start_format[4] = {37, 100, 10, 0};

.visible .entry cz_start(.param .u64 cz_start_param_0)
{
	.reg .pred %p<2>;
	.reg .b64 %rd<5>;
	ld.param.u64 %rd1, [cz_start_param_0];
	setp.eq.u64 %p1, %rd1, 0;
	@%p1 bra END;
	mov.u64 %rd3, cz_start_format;
	cvta.global.u64 %rd4, %rd3;
	{
		.param .b64 param0;
		st.param.b64 [param0+0], %rd4;
		.param .b64 param1;
		st.param.b64 [param1+0], 0;
		.param .b32 retval0;
		call.uni (retval0), vprintf, (param0, param1);
	}
END:
	ret;
}
)CZPTX";
#endif
