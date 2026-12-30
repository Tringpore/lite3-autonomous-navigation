# Laptop-only tools

`ti_ws/`: a **laptop copy** of the course message package `transfer_interfaces`
(`MotionSimpleCMD`: `int32 cmd_code, size, type`; `MotionComplexCMD`: the same + `float64 data`,
like robot-pc's). Only needed to run the pretend-robot tests in `korea_gt/src/lite3_climb/test` on the
laptop. **Never copy it to robot-pc**: robot-pc has the real one in `~/lite3_ws`.

Already built (27 Oct). To rebuild (offline, no internet needed):

    source /opt/ros/jazzy/setup.bash
    cd ~/Documents/30_119_Intelligent_Robotics/lite3_project_bundle/laptop_tools/ti_ws && colcon build

Before the tests:

    source /opt/ros/jazzy/setup.bash
    source ~/Documents/30_119_Intelligent_Robotics/lite3_project_bundle/laptop_tools/ti_ws/install/setup.bash
    source ~/korea_gt/install/setup.bash
