# Generate an embedded C++ header from standalone .metal shader source files.
# Usage: cmake -DOUT_HEADER=... -DSHADER_FILES="f1;f2;..." -P embed_metal_shaders.cmake

set(_out_content "#ifndef LOOM_KERNEL_METAL_SHADERS_EMBED_HPP\n#define LOOM_KERNEL_METAL_SHADERS_EMBED_HPP\n\n")
string(APPEND _out_content "namespace loom_kernel_metal {\n\n")
string(APPEND _out_content "static const char* const kLoomMetalShaderSource =\n")

foreach(_f IN LISTS SHADER_FILES)
  file(READ "${_f}" _src)
  get_filename_component(_base "${_f}" NAME)
  string(APPEND _out_content "// --- ${_base} ---\nR\"LOOM_MSL(${_src}\n)LOOM_MSL\"\n")
endforeach()

string(APPEND _out_content ";\n\n}  // namespace loom_kernel_metal\n\n#endif /* LOOM_KERNEL_METAL_SHADERS_EMBED_HPP */\n")

file(WRITE "${OUT_HEADER}" "${_out_content}")
