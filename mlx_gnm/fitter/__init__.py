# Copyright 2026 Google LLC / mlx-gnm contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-MLX first-order fitter package for GNM."""

from mlx_gnm.fitter.losses import (
    CollisionKind,
    ConvexHullIntersectionLoss,
    ExpressionPriorLoss,
    EyeballCollisionLoss,
    IdentityPriorLoss,
    JointPosePriorLoss,
    L1Robustifier,
    L2Robustifier,
    LandmarkReprojectionLoss,
    Reduction,
    RobustKernelType,
    StickyLipsLoss,
    axis_angle_to_rotation_matrix,
    build_face_loss,
    compute_total_loss,
    compute_vertex_normals,
    configure_loss_terms,
    convex_hull_signed_distance,
    landmark_reprojection_loss,
    load_vertex_groups_map,
    project_pinhole,
    sticky_lips_loss,
)
from mlx_gnm.fitter.mlx_fitter import (
    FittingResult,
    MLXFitter,
    StageConfig,
    independent_images_preset,
    single_image_preset,
    warmup_cosine_schedule,
)

__all__ = [
    "CollisionKind",
    "ConvexHullIntersectionLoss",
    "ExpressionPriorLoss",
    "EyeballCollisionLoss",
    "FittingResult",
    "IdentityPriorLoss",
    "JointPosePriorLoss",
    "L1Robustifier",
    "L2Robustifier",
    "LandmarkReprojectionLoss",
    "MLXFitter",
    "Reduction",
    "RobustKernelType",
    "StageConfig",
    "StickyLipsLoss",
    "axis_angle_to_rotation_matrix",
    "build_face_loss",
    "compute_total_loss",
    "compute_vertex_normals",
    "configure_loss_terms",
    "convex_hull_signed_distance",
    "independent_images_preset",
    "landmark_reprojection_loss",
    "load_vertex_groups_map",
    "project_pinhole",
    "single_image_preset",
    "sticky_lips_loss",
    "warmup_cosine_schedule",
]
