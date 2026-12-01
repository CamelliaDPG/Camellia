project(SeparableGraphNorm)

MESSAGE("Adding executable for SeparableNormTransport2D.")
add_executable( SeparableNormTransport2D "SeparableNormTransport2D.cpp" )

target_link_libraries( SeparableNormTransport2D Camellia )

MESSAGE("Adding executable for VlasovManufactured4D.")
add_executable( VlasovManufactured4D "VlasovManufactured4D.cpp" )

target_link_libraries( VlasovManufactured4D Camellia )
