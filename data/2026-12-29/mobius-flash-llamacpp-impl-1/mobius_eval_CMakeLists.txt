add_executable(mobius-eval mobius-eval.cpp)
target_link_libraries(mobius-eval PRIVATE llama)
target_compile_features(mobius-eval PRIVATE cxx_std_17)
