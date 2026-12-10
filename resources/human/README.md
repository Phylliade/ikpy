Human body model, from the `human_description` package of the mc_rtc framework (BSD 2-Clause License, see `LICENSE`):
https://github.com/jrl-umi3218/human_description, file `urdf/human.urdf` at commit `ec5665aa6078909eeedee173cf0717cdeac8ba07`.

Copyright (c) 2017-2020, CNRS-UM LIRMM, CNRS-AIST JRL, SoftBank Robotics Europe.

Modifications: the `<visual>` and `<collision>` elements were removed, since they referenced meshes that are not
distributed here, and a header comment with the source and license was added. The kinematics, joint limits and
inertials are unchanged.

Each arm has a 3-DoF shoulder (`RArm_0..2`), the elbow flexion (`RForearm_0`), the forearm rotation (`RForearm_1`)
and a 2-DoF wrist (`RWrist_0..1`), from `TorsoLink` to `RHandLink` (`L*` for the left arm).
