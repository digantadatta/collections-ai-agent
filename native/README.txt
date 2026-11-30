_pywhispercpp.cp312-win_amd64.pyd
  whisper.cpp 1.8.5 with ggml Vulkan, statically linked, through the MIT-licensed pywhispercpp 1.5.1 binding.
  Built from the pywhispercpp 1.5.1 source package (PyPI, checksum verified). Needs the Vulkan SDK and Visual Studio
  Build Tools, and a SHORT folder path (Vulkan shader names make the full path longer than Windows allows):

    cmake -S s -B b -G "Visual Studio 17 2022" -A x64 -DBUILD_SHARED_LIBS=OFF -DGGML_VULKAN=ON -DGGML_OPENMP=OFF ^
          -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_SERVER=OFF -DCMAKE_POLICY_VERSION_MINIMUM=3.5
    cmake --build b --config Release --target _pywhispercpp -j 6

  Delete the .pyd and the app uses the processor for speech recognition instead.
