# Table texture source

The release contains 13 random tabletop texture files and three base scene texture files. All 16 match the official [robosuite texture directory](https://github.com/ARISE-Initiative/robosuite/tree/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/robosuite/models/assets/textures) at commit `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` by exact Git blob hash.

[source_manifest.json](source_manifest.json) records each original/local path, Git blob, and SHA-256. [LICENSE.robosuite.txt](LICENSE.robosuite.txt) is the complete [upstream license](https://github.com/ARISE-Initiative/robosuite/blob/5ce6643f3092639d08f7b0f90ed1c6a84f50552c/LICENSE): MIT, copyright 2022 Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab, with its included MuJoCo notice retained. No texture-specific overriding notice was present in the pinned upstream tree.

## Archive-only textures

Seven earlier images could not be matched to a documented original distribution and are excluded from the release:

- `bamboo.png`
- `dark_wood_planks_2.png`
- `gray_wood_planks.png`
- `red-wood.png`
- `walnut_wood_grain.png`
- `warm_wood_grain_2.png`
- `wood_grain_1.png`

Their original checksums remain in the manifest and their bytes remain in `archive/insertjoco/main`. Some filenames also occur in RoboCasa configuration, but filename similarity is not source verification.

The material randomization pool now has 13 choices instead of 20; the brushed-steel choice continues to use the base scene's `table_legs_metal` material. This changes the visual sampling distribution. No claim of pixel-identical reproduction of the historical 20-choice domain randomization is made.
