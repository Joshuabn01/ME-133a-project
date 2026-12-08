cmake_minimum_required(VERSION 3.19)
project(me133a_project)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rcl_interfaces REQUIRED)
find_package(rviz_common REQUIRED)
find_package(std_srvs REQUIRED)
find_package(Qt5 REQUIRED COMPONENTS Widgets)

add_library(me133a_control_panel SHARED rviz/control_panel.cpp)
set_target_properties(me133a_control_panel PROPERTIES AUTOMOC ON)
target_compile_features(me133a_control_panel PRIVATE cxx_std_17)
ament_target_dependencies(me133a_control_panel PUBLIC pluginlib rclcpp rcl_interfaces rviz_common std_srvs)
target_link_libraries(me133a_control_panel PUBLIC Qt5::Widgets)
pluginlib_export_plugin_description_file(rviz_common rviz/control_panel.xml)
install(TARGETS me133a_control_panel LIBRARY DESTINATION lib RUNTIME DESTINATION bin)

ament_python_install_package(${PROJECT_NAME})
configure_file(scripts/trajectory ${CMAKE_CURRENT_BINARY_DIR}/trajectory COPYONLY)
file(CHMOD ${CMAKE_CURRENT_BINARY_DIR}/trajectory PERMISSIONS
  OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)
install(PROGRAMS ${CMAKE_CURRENT_BINARY_DIR}/trajectory DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch FILES_MATCHING PATTERN "*.py")
install(DIRECTORY urdf/ DESTINATION share/${PROJECT_NAME}/urdf FILES_MATCHING PATTERN "*.urdf")
install(FILES rod_visualization.rviz DESTINATION share/${PROJECT_NAME}/rviz)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  foreach(suite demo grasp inverse_kinematics robot_dynamics singularity copyright flake8 pep257)
    ament_add_pytest_test(${suite} test/test_${suite}.py
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} TIMEOUT 120)
  endforeach()
endif()

ament_package()
