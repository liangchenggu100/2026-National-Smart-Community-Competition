cmake_minimum_required(VERSION 3.0.2)
project(cv_kings_pkg)

## 启用 C++11（仅当你有 C++ 节点时）
# add_compile_options(-std=c++11)

################################################
## 查找依赖包 ##
################################################
find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  sensor_msgs
  message_generation
)

################################################
## 声明消息、服务、动作文件 ##
################################################

## 服务文件定义（srv 目录下）
add_service_files(
  FILES
  VisionDetection.srv
)

## 如果未来要添加 msg，可取消注释以下部分
# add_message_files(
#   FILES
#   ExampleMessage.msg
# )

## 生成消息与服务文件
generate_messages(
  DEPENDENCIES
  std_msgs
  sensor_msgs
)

################################################
## catkin 包配置 ##
################################################
catkin_package(
  CATKIN_DEPENDS
    message_runtime
    rospy
    std_msgs
    sensor_msgs
)

################################################
## 构建与包含目录 ##
################################################
include_directories(
  ${catkin_INCLUDE_DIRS}
)

################################################
## Python 节点安装（可选） ##
################################################
## 如果你的 Python 节点在 scripts/ 下，建议添加以下几行：
catkin_install_python(PROGRAMS
  scripts/yolov5_service_server.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

################################################
## 其他说明（可选） ##
################################################
## 如果未来你有 C++ 节点，可在下方添加：
# add_executable(${PROJECT_NAME}_node src/${PROJECT_NAME}_node.cpp)
# target_link_libraries(${PROJECT_NAME}_node ${catkin_LIBRARIES})
# add_dependencies(${PROJECT_NAME}_node ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
