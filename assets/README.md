# Assets

`universal_robots_ur5e/` is copied from
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), commit
`eea4c7431b63da8278b0ff31638e0b0e941cec0e` (2026-11-23). Nothing was changed except dropping the preview image
`ur5e.png`. It keeps its own BSD-3-Clause license in
`universal_robots_ur5e/LICENSE`.

The link collision shapes in `ur5e.xml` are capsules and cylinders, so
arm-to-arm and arm-to-branch checks stay cheap.
