# IndustReal mesh source

The three files under `mesh/industreal_pegs/` match the official [IsaacGymEnvs source directory](https://github.com/isaac-sim/IsaacGymEnvs/tree/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/assets/industreal/mesh/industreal_pegs) byte for byte by Git blob identity. The pinned upstream commit is `aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3`; the repository was previously hosted under NVIDIA-Omniverse.

| File | Git blob SHA-1 | SHA-256 |
| --- | --- | --- |
| `industreal_round_peg_8mm.obj` | `2c089ce02ec0e36161b09c9b0c671576630f9f13` | `5cca199fcc0abc6a41bf2865ce38575b91b0f04a0c959b75c2875eed88ae722e` |
| `industreal_tray_insert_round_peg_8mm.obj` | `0757d0046e5c792eca1e2d84b32b6546a55c89fb` | `2bfcb1300af64cd363813029008e6c12ed9ba4660989bb0c7f8d8fb419771eed` |
| `industreal_tray_insert_round_peg_8mm.mtl` | `e492a8c3f38a8fcd01f9cd97a3f5be68f1593a95` | `196f94cfcfab79dd1e227018d53cd92b1ed7c2f8538657fd45092324cd80d222` |

The adjacent [LICENSE.isaacgymenvs.txt](LICENSE.isaacgymenvs.txt) retains the upstream BSD-3-Clause license, copyright NVIDIA 2018–2023. The upstream [Factory acknowledgment](https://github.com/isaac-sim/IsaacGymEnvs/blob/aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3/assets/licenses/factory-acknowledgments.txt), copied as [factory-acknowledgments.txt](factory-acknowledgments.txt), identifies the custom peg and hole assets as distributed under that license. The insert tray is the peg's matching hole fixture; the unrelated Bullet tray license is not substituted based on the word “tray.”

The XML integration is project code; this record identifies the imported mesh/material bytes and preserves their upstream notices.
