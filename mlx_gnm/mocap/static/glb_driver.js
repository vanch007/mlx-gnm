/* Real-time Textured GLB / VRM / Humanoit Game Rig Retargeting Driver for Three.js r134 */
(function () {
  // Canonical GNM 64-joint -> multi-ecosystem alias dictionary (Humanoit UE5, Mixamo, Godot, VRM)
  const GNM_ALIASES = {
    hips: ['pelvis', 'hips', 'j_bip_c_hips'],
    spine_1: ['spine_01', 'spine', 'spine1', 'j_bip_c_spine'],
    spine_2: ['spine_03', 'spine1', 'chest', 'spine2', 'j_bip_c_chest'],
    spine_3: ['spine_05', 'spine2', 'upperchest', 'j_bip_c_upperchest'],
    neck: ['neck_01', 'neck', 'j_bip_c_neck'],
    head: ['head', 'j_bip_c_head'],
    left_eye: ['left_eye', 'lefteye', 'eye_l', 'j_adj_l_faceeye'],
    right_eye: ['right_eye', 'righteye', 'eye_r', 'j_adj_r_faceeye'],
    left_shoulder: ['clavicle_l', 'leftshoulder', 'j_bip_l_shoulder'],
    left_arm: ['upperarm_l', 'leftarm', 'leftupperarm', 'j_bip_l_upperarm'],
    left_elbow: ['lowerarm_l', 'leftforearm', 'leftlowerarm', 'j_bip_l_lowerarm'],
    left_hand: ['hand_l', 'lefthand', 'j_bip_l_hand'],
    right_shoulder: ['clavicle_r', 'rightshoulder', 'j_bip_r_shoulder'],
    right_arm: ['upperarm_r', 'rightarm', 'rightupperarm', 'j_bip_r_upperarm'],
    right_elbow: ['lowerarm_r', 'rightforearm', 'rightlowerarm', 'j_bip_r_lowerarm'],
    right_hand: ['hand_r', 'righthand', 'j_bip_r_hand'],
    left_leg: ['thigh_l', 'leftupleg', 'leftupperleg', 'j_bip_l_upperleg'],
    left_knee: ['calf_l', 'leftleg', 'leftlowerleg', 'j_bip_l_lowerleg'],
    left_foot: ['foot_l', 'leftfoot', 'j_bip_l_foot'],
    left_toe_base: ['ball_l', 'lefttoebase', 'lefttoes', 'j_bip_l_toebase'],
    right_leg: ['thigh_r', 'rightupleg', 'rightupperleg', 'j_bip_r_upperleg'],
    right_knee: ['calf_r', 'rightleg', 'rightlowerleg', 'j_bip_r_lowerleg'],
    right_foot: ['foot_r', 'rightfoot', 'j_bip_r_foot'],
    right_toe_base: ['ball_r', 'righttoebase', 'righttoes', 'j_bip_r_toebase'],
  };

  for (const [side, s, jSide] of [['left', 'l', 'l'], ['right', 'r', 'r']]) {
    const capSide = side[0].toUpperCase() + side.slice(1);
    for (const [gnmD, vrmD, godotD] of [
      ['thumb', 'Thumb', 'Thumb'],
      ['index', 'Index', 'Index'],
      ['middle', 'Middle', 'Middle'],
      ['ring', 'Ring', 'Ring'],
      ['pinky', 'Little', 'Little'],
    ]) {
      const mixD = gnmD[0].toUpperCase() + gnmD.slice(1);
      const godotPh = gnmD === 'thumb' ? ['metacarpal', 'proximal', 'distal'] : ['proximal', 'intermediate', 'distal'];
      for (const j of [1, 2, 3]) {
        const vrmIdx = j;
        GNM_ALIASES[`${side}_hand_${gnmD}_${j}`] = [
          `${gnmD}_0${j}_${s}`,
          `${side}hand${gnmD}${j}`,
          `${side}${godotD.toLowerCase()}${godotPh[j - 1]}`,
          `j_bip_${jSide}_${gnmD === 'pinky' ? 'little' : gnmD}${vrmIdx}`,
        ];
      }
      void capSide; void vrmD; void mixD;
    }
  }

  // VRM 0.x humanoid bone name -> GNM joint name
  const VRM_TO_GNM = {
    hips: 'hips', spine: 'spine_1', chest: 'spine_2', upperChest: 'spine_3',
    neck: 'neck', head: 'head', leftEye: 'left_eye', rightEye: 'right_eye',
    leftShoulder: 'left_shoulder', leftUpperArm: 'left_arm', leftLowerArm: 'left_elbow', leftHand: 'left_hand',
    rightShoulder: 'right_shoulder', rightUpperArm: 'right_arm', rightLowerArm: 'right_elbow', rightHand: 'right_hand',
    leftUpperLeg: 'left_leg', leftLowerLeg: 'left_knee', leftFoot: 'left_foot', leftToes: 'left_toe_base',
    rightUpperLeg: 'right_leg', rightLowerLeg: 'right_knee', rightFoot: 'right_foot', rightToes: 'right_toe_base',
    leftThumbProximal: 'left_hand_thumb_1', leftThumbIntermediate: 'left_hand_thumb_2', leftThumbDistal: 'left_hand_thumb_3',
    leftIndexProximal: 'left_hand_index_1', leftIndexIntermediate: 'left_hand_index_2', leftIndexDistal: 'left_hand_index_3',
    leftMiddleProximal: 'left_hand_middle_1', leftMiddleIntermediate: 'left_hand_middle_2', leftMiddleDistal: 'left_hand_middle_3',
    leftRingProximal: 'left_hand_ring_1', leftRingIntermediate: 'left_hand_ring_2', leftRingDistal: 'left_hand_ring_3',
    leftLittleProximal: 'left_hand_pinky_1', leftLittleIntermediate: 'left_hand_pinky_2', leftLittleDistal: 'left_hand_pinky_3',
    rightThumbProximal: 'right_hand_thumb_1', rightThumbIntermediate: 'right_hand_thumb_2', rightThumbDistal: 'right_hand_thumb_3',
    rightIndexProximal: 'right_hand_index_1', rightIndexIntermediate: 'right_hand_index_2', rightIndexDistal: 'right_hand_index_3',
    rightMiddleProximal: 'right_hand_middle_1', rightMiddleIntermediate: 'right_hand_middle_2', rightMiddleDistal: 'right_hand_middle_3',
    rightRingProximal: 'right_hand_ring_1', rightRingIntermediate: 'right_hand_ring_2', rightRingDistal: 'right_hand_ring_3',
    rightLittleProximal: 'right_hand_pinky_1', rightLittleIntermediate: 'right_hand_pinky_2', rightLittleDistal: 'right_hand_pinky_3',
  };

  // Limb segment child pairs used for rest-pose 3D frame alignment (handles A-pose <-> T-pose & palm/finger roll!)
  const ALIGN_CHILD = {
    left_shoulder: 'left_arm',
    right_shoulder: 'right_arm',
    left_arm: 'left_elbow',
    left_elbow: 'left_hand',
    right_arm: 'right_elbow',
    right_elbow: 'right_hand',
    left_hand: 'left_hand_middle_1',
    right_hand: 'right_hand_middle_1',
    left_leg: 'left_knee',
    left_knee: 'left_foot',
    right_leg: 'right_knee',
    right_knee: 'right_foot',
  };
  for (const side of ['left', 'right']) {
    for (const d of ['thumb', 'index', 'middle', 'ring', 'pinky']) {
      ALIGN_CHILD[`${side}_hand_${d}_1`] = `${side}_hand_${d}_2`;
      ALIGN_CHILD[`${side}_hand_${d}_2`] = `${side}_hand_${d}_3`;
    }
  }

  // Build exact orthonormal basis quaternion aligning (uTgt, refTgt) -> (uGnm, refGnm) (swing + axial twist!)
  function computeFrameAlignQ(uTgt, refTgt, uGnm, refGnm) {
    const q = new THREE.Quaternion();
    const xT = uTgt.clone().normalize();
    const xG = uGnm.clone().normalize();
    if (!refTgt || !refGnm) {
      q.setFromUnitVectors(xT, xG);
      return q;
    }
    const zT = new THREE.Vector3().crossVectors(xT, refTgt);
    const zG = new THREE.Vector3().crossVectors(xG, refGnm);
    if (zT.lengthSq() < 1e-6 || zG.lengthSq() < 1e-6) {
      q.setFromUnitVectors(xT, xG);
      return q;
    }
    zT.normalize(); zG.normalize();
    const yT = new THREE.Vector3().crossVectors(zT, xT).normalize();
    const yG = new THREE.Vector3().crossVectors(zG, xG).normalize();
    const mT = new THREE.Matrix4().makeBasis(xT, yT, zT);
    const mG = new THREE.Matrix4().makeBasis(xG, yG, zG);
    const mAlign = new THREE.Matrix4().multiplyMatrices(mG, mT.clone().transpose());
    q.setFromRotationMatrix(mAlign).normalize();
    return q;
  }

  // VRM 0.x / 1.0 morph target fallbacks mapped from ARKit-51 channels
  const VRM_MORPH_ALIASES = {
    eyeBlinkLeft: ['blinkleft', 'fcl_eye_close_l', 'blink_l', 'eye_close_l', 'blink'],
    eyeBlinkRight: ['blinkright', 'fcl_eye_close_r', 'blink_r', 'eye_close_r', 'blink'],
    eyeWideLeft: ['surprised', 'fcl_eye_surprised'],
    eyeWideRight: ['surprised', 'fcl_eye_surprised'],
    eyeSquintLeft: ['relaxed', 'fcl_eye_joy'],
    eyeSquintRight: ['relaxed', 'fcl_eye_joy'],
    jawOpen: ['aa', 'fcl_mth_a', 'a', 'mouth_a'],
    mouthFunnel: ['oh', 'fcl_mth_o', 'o', 'mouth_o'],
    mouthPucker: ['ou', 'fcl_mth_u', 'u', 'mouth_u'],
    mouthStretchLeft: ['ee', 'fcl_mth_e', 'e', 'mouth_e'],
    mouthStretchRight: ['ee', 'fcl_mth_e', 'e', 'mouth_e'],
    mouthDimpleLeft: ['ih', 'fcl_mth_i', 'i', 'mouth_i'],
    mouthDimpleRight: ['ih', 'fcl_mth_i', 'i', 'mouth_i'],
    mouthSmileLeft: ['smile', 'happy', 'laugh', 'fcl_mth_fun', 'fcl_mth_joy', 'joy'],
    mouthSmileRight: ['smile', 'happy', 'laugh', 'fcl_mth_fun', 'fcl_mth_joy', 'joy'],
    mouthFrownLeft: ['sad', 'fcl_mth_sorrow', 'sorrow'],
    mouthFrownRight: ['sad', 'fcl_mth_sorrow', 'sorrow'],
    browDownLeft: ['angry', 'fcl_brw_angry'],
    browDownRight: ['angry', 'fcl_brw_angry'],
    browInnerUp: ['sad', 'fcl_brw_sorrow', 'sorrow'],
    browOuterUpLeft: ['surprised', 'fcl_brw_surprised'],
    browOuterUpRight: ['surprised', 'fcl_brw_surprised'],
  };

  function normBoneName(s) {
    return String(s || '')
      .replace(/^.*[:|]/, '')
      .replace(/^mixamorig\d*_?/i, '')
      .replace(/[^a-z0-9_]/gi, '')
      .toLowerCase();
  }
  function normBoneFlat(s) {
    return normBoneName(s).replace(/_/g, '');
  }

  function createDriver(scene, renderer) {
    const loader = new THREE.GLTFLoader();
    const rootGroup = new THREE.Group();
    rootGroup.visible = false;
    scene.add(rootGroup);

    let activeModelUrl = null;
    let modelPivot = null;
    let boneMap = {};            // gnmName -> THREE.Object3D
    let orderedEntries = [];     // parent-before-child array of { gnmName, gnmIdx, bone, restWorldQ, alignQ }
    let allBoneRestLocal = [];   // { bone, q, p }
    let tgtHipsRestWorld = new THREE.Vector3();
    let tgtLegH = 0.82;
    let tgtFootSoleOffset = 0.0;
    let heightCm = 165.0;
    let materialRecords = [];    // { mat, transparent, opacity, depthWrite, alphaTest }
    let morphTargets = [];       // { mesh, map: { arkitName -> [idx, ...] }, fallbackBlink: [idx,...] }
    let lookdevCtrl = null;      // optional GNMSkinLookdev controller (SSS + dynamic wrinkle maps)
    let physicsCtrl = null;      // optional secondary twist + cloth spring physics controller
    let vrmSpringCtrl = null;    // optional universal VRM 0.x/1.0 SpringBone hair/skirt physics controller
    let vrmEyeLimits = null;     // optional VRM 1.0 lookAt max eye yaw/pitch radians (prevents flat anime iris clipping!)
    let arkitNameToIdx = null;   // cached ARKit name -> channel index for zero-GC wrinkle updates
    let motionRig = null;        // parsed `/api/motion_rig` payload
    let lastHeadPos = new THREE.Vector3(0, 1.48, 0);
    let rigBindDone = false;

    // Reusable scratch math objects (zero GC per frame)
    const _vA = new THREE.Vector3();
    const _vB = new THREE.Vector3();
    const _vC = new THREE.Vector3();
    const _qA = new THREE.Quaternion();
    const _qB = new THREE.Quaternion();
    const _qC = new THREE.Quaternion();
    const _qParent = new THREE.Quaternion();
    const _mParent = new THREE.Matrix4();
    const _mParentInv = new THREE.Matrix4();

    function disposeCurrentModel() {
      if (modelPivot) {
        rootGroup.remove(modelPivot);
        modelPivot.traverse(obj => {
          if (obj.geometry) obj.geometry.dispose();
          if (obj.material) {
            const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
            mats.forEach(m => {
              if (m.map && m.map.dispose) m.map.dispose();
              if (m.dispose) m.dispose();
            });
          }
        });
        modelPivot = null;
      }
      boneMap = {};
      orderedEntries = [];
      allBoneRestLocal = [];
      materialRecords = [];
      morphTargets = [];
      lookdevCtrl = null;
      physicsCtrl = null;
      vrmSpringCtrl = null;
      vrmEyeLimits = null;
      rigBindDone = false;
      activeModelUrl = null;
    }

    function collectBones(gltf) {
      const map = {};
      const byNorm = new Map();
      const byFlat = new Map();
      const byGltfIndex = new Map();

      // Build exact glTF nodeIndex -> Three.js Object3D map using parser.associations (immune to duplicate names / spaces / dots!)
      const assoc = gltf.parser && gltf.parser.associations;
      gltf.scene.traverse(o => {
        if (assoc && assoc.has(o)) {
          const info = assoc.get(o);
          if (info && typeof info.nodes === 'number') byGltfIndex.set(info.nodes, o);
        }
        // Only register non-mesh objects (or bones) as bone candidates so a mesh named "head" never hijacks the head bone!
        if (o.name && (!o.isMesh || o.isBone)) {
          const nk = normBoneName(o.name);
          const fk = normBoneFlat(o.name);
          if (!byNorm.has(nk) || o.isBone) byNorm.set(nk, o);
          if (!byFlat.has(fk) || o.isBone) byFlat.set(fk, o);
        }
      });

      // 1. Prefer VRM 0.x / 1.0 humanoid metadata when present (exact glTF node index!)
      const json = gltf.parser && gltf.parser.json;
      const isVrm1 = Boolean(json && json.extensions && json.extensions.VRMC_vrm);
      const vrmExt = json && json.extensions && (json.extensions.VRMC_vrm || json.extensions.VRM);
      const mapVrmBoneKey = (k) => {
        // VRM 1.0 uses (Metacarpal, Proximal, Distal) for thumb instead of VRM 0.x (Proximal, Intermediate, Distal)
        if (isVrm1) {
          if (k === 'leftThumbMetacarpal') return 'left_hand_thumb_1';
          if (k === 'leftThumbProximal') return 'left_hand_thumb_2';
          if (k === 'rightThumbMetacarpal') return 'right_hand_thumb_1';
          if (k === 'rightThumbProximal') return 'right_hand_thumb_2';
        }
        return VRM_TO_GNM[k];
      };
      if (vrmExt && vrmExt.humanoid && vrmExt.humanoid.humanBones) {
        const hb = vrmExt.humanoid.humanBones;
        const resolveNode = (nodeIdx) => {
          if (byGltfIndex.has(nodeIdx)) return byGltfIndex.get(nodeIdx);
          const nodeDef = json.nodes && json.nodes[nodeIdx];
          if (!nodeDef || !nodeDef.name) return null;
          return byNorm.get(normBoneName(nodeDef.name)) || byFlat.get(normBoneFlat(nodeDef.name)) || null;
        };
        if (Array.isArray(hb)) {
          for (const entry of hb) {
            const gnmName = mapVrmBoneKey(entry.bone);
            if (gnmName && !map[gnmName]) {
              const obj = resolveNode(entry.node);
              if (obj) map[gnmName] = obj;
            }
          }
        } else if (typeof hb === 'object') {
          for (const [k, v] of Object.entries(hb)) {
            const gnmName = mapVrmBoneKey(k);
            if (gnmName && v && typeof v.node === 'number' && !map[gnmName]) {
              const obj = resolveNode(v.node);
              if (obj) map[gnmName] = obj;
            }
          }
        }
      }

      // 2. Fill remaining joints by exact/normalized alias dictionary (Humanoit UE5, Mixamo, Godot, VRM)
      for (const [gnmName, aliases] of Object.entries(GNM_ALIASES)) {
        if (map[gnmName]) continue;
        for (const al of aliases) {
          const hit = byNorm.get(al) || byFlat.get(al.replace(/_/g, ''));
          if (hit) { map[gnmName] = hit; break; }
        }
      }
      return map;
    }

    function computeFacingAndScale(rawScene, map) {
      modelPivot = new THREE.Group();
      modelPivot.add(rawScene);
      rootGroup.add(modelPivot);
      rootGroup.position.set(0, 0, 0);
      rootGroup.updateMatrixWorld(true);

      // Measure TRUE bone-space upright span (immune to unskinned mesh Box3 axes like Mixamo's ±90° X Character root!)
      const lFoot = map.left_foot, rFoot = map.right_foot;
      const headB = map.head || map.neck;
      let boneSpan = 0;
      if (headB && (lFoot || rFoot)) {
        headB.getWorldPosition(_vA);
        let fy = Infinity;
        if (lFoot) { lFoot.getWorldPosition(_vB); fy = Math.min(fy, _vB.y); }
        if (rFoot) { rFoot.getWorldPosition(_vC); fy = Math.min(fy, _vC.y); }
        boneSpan = Math.abs(_vA.y - fy);
      }
      // Fallback to Box3 only if skeleton lacks head/feet
      const box = new THREE.Box3().setFromObject(rawScene);
      const sz = new THREE.Vector3();
      box.getSize(sz);
      const measureH = boneSpan > 1e-4 ? boneSpan : sz.y;
      let sFactor = 1.0;
      if (measureH > 2.20 || (measureH > 1e-4 && measureH < 0.90)) {
        // Normalize any tiny (<0.9m) or oversized (>2.2m, e.g. HVGirl 23m / cm-space) rig cleanly to ~1.60m stature
        sFactor = (boneSpan > 1e-4 ? 1.40 : 1.62) / measureH;
      }
      modelPivot.scale.setScalar(sFactor);
      rootGroup.updateMatrixWorld(true);

      // Facing check: GNM is +Z forward, +X character LEFT (`leftUpperArm.x > rightUpperArm.x`).
      // If target faces -Z (e.g., VRM 0.x AliciaSolid / Soldier.glb), rotate pivot Y by PI.
      const lArm = map.left_arm || map.left_leg || map.left_shoulder;
      const rArm = map.right_arm || map.right_leg || map.right_shoulder;
      if (lArm && rArm) {
        lArm.getWorldPosition(_vA);
        rArm.getWorldPosition(_vB);
        if (_vA.x < _vB.x) {
          modelPivot.rotation.y = Math.PI;
          rootGroup.updateMatrixWorld(true);
        }
      }

      // Compute grounded position using bones (reliable even for Mixamo ±90° X root nodes)
      let footWorldY = 0, footCenterX = 0, footCenterZ = 0, footCnt = 0;
      for (const fb of [lFoot, rFoot]) {
        if (!fb) continue;
        fb.getWorldPosition(_vA);
        footWorldY = footCnt === 0 ? _vA.y : Math.min(footWorldY, _vA.y);
        footCenterX += _vA.x; footCenterZ += _vA.z; footCnt++;
      }
      const box2 = new THREE.Box3().setFromObject(rawScene);
      const solePad = 0.075; // ankle-to-sole vertical height in meters
      const groundMinY = footCnt > 0 ? Math.min(box2.min.y, footWorldY - solePad) : box2.min.y;
      const centerX = footCnt > 0 ? (footCenterX / footCnt) : (0.5 * (box2.min.x + box2.max.x));
      const centerZ = footCnt > 0 ? (footCenterZ / footCnt) : (0.5 * (box2.min.z + box2.max.z));
      // Use exact ankle-minus-sole grounding when Box3 min.y is skewed by Mixamo ±90° X mesh rotation
      const useMinY = (footCnt > 0 && Math.abs(box2.min.y - (footWorldY - solePad)) > 0.25)
        ? (footWorldY - solePad)
        : groundMinY;
      modelPivot.position.set(-centerX, -useMinY, -centerZ);
      rootGroup.updateMatrixWorld(true);

      if (headB && footCnt > 0) {
        headB.getWorldPosition(_vA);
        heightCm = Math.round((_vA.y + 0.20) * 1000) / 10;
      } else {
        const box3 = new THREE.Box3().setFromObject(rawScene);
        heightCm = Math.round((box3.max.y - box3.min.y) * 1000) / 10;
      }

      // Record rest world/local transforms for every mapped bone
      allBoneRestLocal = [];
      rawScene.traverse(o => {
        if (o.isBone || Object.values(map).includes(o)) {
          allBoneRestLocal.push({ bone: o, q: o.quaternion.clone(), p: o.position.clone() });
        }
      });

      if (map.hips) {
        map.hips.getWorldPosition(tgtHipsRestWorld);
      } else {
        tgtHipsRestWorld.set(0, 0.9, 0);
      }
      let minFootY = 0.08;
      if (lFoot && rFoot) {
        lFoot.getWorldPosition(_vA);
        rFoot.getWorldPosition(_vB);
        minFootY = Math.min(_vA.y, _vB.y);
      } else if (lFoot || rFoot) {
        (lFoot || rFoot).getWorldPosition(_vA);
        minFootY = _vA.y;
      }
      tgtLegH = Math.max(0.25, tgtHipsRestWorld.y - minFootY);
      tgtFootSoleOffset = Math.max(0.0, minFootY);
    }

    function collectMaterialsAndMorphs(rawScene) {
      const seenMat = new Set();
      materialRecords = [];
      morphTargets = [];

      rawScene.traverse(o => {
        if (!o.isMesh && !o.isSkinnedMesh) return;
        o.frustumCulled = false;
        o.castShadow = true;
        o.receiveShadow = true;
        const mats = Array.isArray(o.material) ? o.material : [o.material];
        mats.forEach(m => {
          if (!m || seenMat.has(m)) return;
          seenMat.add(m);
          materialRecords.push({
            mat: m,
            transparent: Boolean(m.transparent),
            opacity: typeof m.opacity === 'number' ? m.opacity : 1.0,
            depthWrite: typeof m.depthWrite === 'boolean' ? m.depthWrite : true,
            alphaTest: typeof m.alphaTest === 'number' ? m.alphaTest : 0.0,
          });
        });

        if (o.morphTargetDictionary && o.morphTargetInfluences) {
          const dict = o.morphTargetDictionary;
          const normDict = {};
          for (const [k, idx] of Object.entries(dict)) {
            normDict[k.toLowerCase()] = idx;
          }
          morphTargets.push({ mesh: o, dict, normDict });
        }
      });
    }

    function bindToMotionRig() {
      orderedEntries = [];
      if (!motionRig || !modelPivot) return;
      // Ensure model is in clean rest pose when measuring alignment quaternions
      for (const r of allBoneRestLocal) {
        r.bone.quaternion.copy(r.q);
        r.bone.position.copy(r.p);
      }
      rootGroup.position.set(0, 0, 0);
      rootGroup.updateMatrixWorld(true);

      const gnmNameToIdx = {};
      motionRig.joint_names.forEach((n, i) => { gnmNameToIdx[n] = i; });
      const gnmBind = motionRig.bind_joints;

      // Precompute exact 3D palm-plane reference vectors for Left & Right hands (fixes hand/finger twist roll!)
      const palmRef = {};
      for (const side of ['left', 'right']) {
        const bIdx = boneMap[`${side}_hand_index_1`];
        const bPnk = boneMap[`${side}_hand_pinky_1`];
        const iIdx = gnmNameToIdx[`${side}_hand_index_1`];
        const iPnk = gnmNameToIdx[`${side}_hand_pinky_1`];
        if (bIdx && bPnk && typeof iIdx === 'number' && typeof iPnk === 'number') {
          const pI = new THREE.Vector3(), pP = new THREE.Vector3();
          bIdx.getWorldPosition(pI); bPnk.getWorldPosition(pP);
          const gI = gnmBind[iIdx], gP = gnmBind[iPnk];
          palmRef[side] = {
            tgt: pI.sub(pP).normalize(),
            gnm: new THREE.Vector3(gI[0] - gP[0], gI[1] - gP[1], gI[2] - gP[2]).normalize(),
          };
        }
      }

      const alignByGnm = {};
      const entries = [];
      for (const [gnmName, bone] of Object.entries(boneMap)) {
        const gnmIdx = gnmNameToIdx[gnmName];
        if (typeof gnmIdx !== 'number') continue;
        const restWorldQ = new THREE.Quaternion();
        bone.getWorldQuaternion(restWorldQ);

        let alignQ = new THREE.Quaternion(); // identity default (torso/neck/head/feet/eyes)
        const childGnmName = ALIGN_CHILD[gnmName];
        if (childGnmName && boneMap[childGnmName] && typeof gnmNameToIdx[childGnmName] === 'number') {
          const cIdx = gnmNameToIdx[childGnmName];
          bone.getWorldPosition(_vA);
          boneMap[childGnmName].getWorldPosition(_vB);
          const uTgt = _vB.clone().sub(_vA);
          const bp = gnmBind[gnmIdx], cp = gnmBind[cIdx];
          const uGnm = new THREE.Vector3(cp[0] - bp[0], cp[1] - bp[1], cp[2] - bp[2]);
          if (uTgt.lengthSq() > 1e-6 && uGnm.lengthSq() > 1e-6) {
            const side = gnmName.startsWith('left_') ? 'left' : (gnmName.startsWith('right_') ? 'right' : null);
            const isHandOrFinger = gnmName.includes('_hand');
            if (isHandOrFinger && side && palmRef[side]) {
              // Full 2-vector swing + twist frame alignment for hands & fingers!
              alignQ = computeFrameAlignQ(uTgt, palmRef[side].tgt, uGnm, palmRef[side].gnm);
            } else {
              // Use world +Z forward as secondary twist anchor for arms/shoulders/legs
              const fwd = new THREE.Vector3(0, 0, 1);
              alignQ = computeFrameAlignQ(uTgt, fwd, uGnm, fwd);
            }
          }
        }
        alignByGnm[gnmName] = alignQ;
        // Depth in Three.js scene graph guarantees strict parent-before-child evaluation order
        let depth = 0, p = bone.parent;
        while (p) { depth++; p = p.parent; }
        entries.push({ gnmName, gnmIdx, bone, restWorldQ, alignQ, depth });
      }
      // Distal finger phalanges (`*_3`) have no `_4` bone in boneMap -> inherit parent `*_2`'s exact 3D frame alignment!
      for (const ent of entries) {
        if (ent.gnmName.endsWith('_3') && ent.gnmName.includes('_hand_')) {
          const parentName = ent.gnmName.slice(0, -2) + '_2';
          if (alignByGnm[parentName]) ent.alignQ.copy(alignByGnm[parentName]);
        }
      }
      entries.sort((a, b) => a.depth - b.depth);
      orderedEntries = entries;

      // Pre-resolve ARKit-51 -> morphTargetIndices for each SkinnedMesh
      const arkitNames = motionRig.arkit_names || [];
      arkitNameToIdx = {};
      for (let k = 0; k < arkitNames.length; k++) arkitNameToIdx[arkitNames[k]] = k;
      for (const mt of morphTargets) {
        mt.resolved = new Array(arkitNames.length);
        for (let k = 0; k < arkitNames.length; k++) {
          const ak = arkitNames[k];
          const hit = [];
          if (Object.prototype.hasOwnProperty.call(mt.dict, ak)) {
            hit.push(mt.dict[ak]);
          } else if (Object.prototype.hasOwnProperty.call(mt.normDict, ak.toLowerCase())) {
            hit.push(mt.normDict[ak.toLowerCase()]);
          } else if (VRM_MORPH_ALIASES[ak]) {
            for (const al of VRM_MORPH_ALIASES[ak]) {
              if (Object.prototype.hasOwnProperty.call(mt.normDict, al)) {
                hit.push(mt.normDict[al]);
                break;
              }
            }
          }
          mt.resolved[k] = hit;
        }
      }
      rigBindDone = true;
    }

    async function loadModel(url) {
      if (activeModelUrl === url && modelPivot) return { heightCm };
      disposeCurrentModel();
      const gltf = await new Promise((resolve, reject) => {
        loader.load(url, resolve, undefined, reject);
      });
      activeModelUrl = url;
      boneMap = collectBones(gltf);
      computeFacingAndScale(gltf.scene, boneMap);
      lookdevCtrl = (window.GNMSkinLookdev && window.GNMSkinLookdev.enhanceAvatarLookdev)
        ? window.GNMSkinLookdev.enhanceAvatarLookdev(gltf.scene, renderer, url)
        : null;
      physicsCtrl = (window.GNMSkinLookdev && window.GNMSkinLookdev.createSecondaryPhysics)
        ? window.GNMSkinLookdev.createSecondaryPhysics(gltf.scene)
        : null;
      vrmSpringCtrl = (window.GNMVrmSpringBone && window.GNMVrmSpringBone.createSpringBoneController)
        ? window.GNMVrmSpringBone.createSpringBoneController(gltf, modelPivot)
        : null;
      const la = gltf.parser && gltf.parser.json && gltf.parser.json.extensions && gltf.parser.json.extensions.VRMC_vrm && gltf.parser.json.extensions.VRMC_vrm.lookAt;
      if (la) {
        const yawDeg = Math.max(4, Math.min(18, Number((la.rangeMapHorizontalOuter && la.rangeMapHorizontalOuter.outputScale) || 8)));
        const pitchDeg = Math.max(3, Math.min(14, Number((la.rangeMapVerticalDown && la.rangeMapVerticalDown.outputScale) || 6)));
        vrmEyeLimits = { yaw: yawDeg * Math.PI / 180, pitch: pitchDeg * Math.PI / 180 };
      } else {
        vrmEyeLimits = null;
      }
      collectMaterialsAndMorphs(gltf.scene);
      if (motionRig) bindToMotionRig();
      return {
        heightCm,
        mappedBones: Object.keys(boneMap).length,
        morphMeshes: morphTargets.length,
        springBones: vrmSpringCtrl ? vrmSpringCtrl.links.length : 0,
      };
    }

    function setMotionRig(parsedRig) {
      motionRig = parsedRig;
      if (modelPivot) bindToMotionRig();
    }

    function applyFrame(frameIdx, options) {
      if (!motionRig || !modelPivot || !rigBindDone || !orderedEntries.length) return;
      const footLock = !options || options.footLock !== false;
      const T = motionRig.num_frames;
      const J = motionRig.num_joints;
      const f = Math.max(0, Math.min(T - 1, Math.floor(frameIdx)));
      const qBase = f * J * 4;
      const pBase = f * J * 3;
      const wq = motionRig.worldQuats;
      const wp = motionRig.worldPos;
      const arkit = motionRig.arkitWeights;
      const nAK = (motionRig.arkit_names || []).length;

      // Reset unmapped helper bones cleanly to their rest locals
      rootGroup.position.set(0, 0, 0);
      for (const r of allBoneRestLocal) {
        r.bone.quaternion.copy(r.q);
      }

      // 1. Scale hips world translation relative to rest leg height
      const scale = tgtLegH / Math.max(0.2, motionRig.source_leg_h || 0.82);
      const hBind = motionRig.bind_joints[0];
      const hTargetWorld = _vA.set(
        (wp[pBase] - hBind[0]) * scale + tgtHipsRestWorld.x,
        (wp[pBase + 1] - hBind[1]) * scale + tgtHipsRestWorld.y,
        (wp[pBase + 2] - hBind[2]) * scale + tgtHipsRestWorld.z
      );

      if (boneMap.hips && boneMap.hips.parent) {
        boneMap.hips.parent.updateWorldMatrix(true, false);
        _mParentInv.copy(boneMap.hips.parent.matrixWorld).invert();
        boneMap.hips.position.copy(hTargetWorld.applyMatrix4(_mParentInv));
      }

      // 2. Drive every mapped bone in strict parent-before-child world orientation order
      for (let i = 0; i < orderedEntries.length; i++) {
        const ent = orderedEntries[i];
        const qo = qBase + ent.gnmIdx * 4;
        // gnmWorldQ * R_align * tgtRestWorldQ
        _qA.set(wq[qo], wq[qo + 1], wq[qo + 2], wq[qo + 3]);
        _qB.copy(_qA).multiply(ent.alignQ).multiply(ent.restWorldQ);
        if (ent.bone.parent) {
          ent.bone.parent.updateWorldMatrix(true, false);
          ent.bone.parent.getWorldQuaternion(_qParent);
          _qC.copy(_qParent).invert().multiply(_qB).normalize();
          if (vrmEyeLimits && (ent.gnmName === 'left_eye' || ent.gnmName === 'right_eye')) {
            // Clamp flat/curved anime iris bones cleanly within VRM 1.0 lookAt yaw/pitch bounds
            const eu = new THREE.Euler().setFromQuaternion(_qC, 'YXZ');
            eu.y = Math.max(-vrmEyeLimits.yaw, Math.min(vrmEyeLimits.yaw, eu.y));
            eu.x = Math.max(-vrmEyeLimits.pitch, Math.min(vrmEyeLimits.pitch, eu.x));
            eu.z = 0;
            _qC.setFromEuler(eu);
          }
          ent.bone.quaternion.copy(_qC);
        } else {
          ent.bone.quaternion.copy(_qB).normalize();
        }
        ent.bone.updateMatrixWorld(true);
      }

      if (physicsCtrl && window.GNMSkinLookdev && window.GNMSkinLookdev.stepSecondaryPhysics) {
        window.GNMSkinLookdev.stepSecondaryPhysics(physicsCtrl, f);
      }

      // 3. Soft anti-penetration floor clamp so feet stay solidly grounded
      if (footLock && (boneMap.left_foot || boneMap.right_foot)) {
        let minFootY = Infinity;
        if (boneMap.left_foot) {
          boneMap.left_foot.getWorldPosition(_vB);
          minFootY = Math.min(minFootY, _vB.y - tgtFootSoleOffset);
        }
        if (boneMap.right_foot) {
          boneMap.right_foot.getWorldPosition(_vC);
          minFootY = Math.min(minFootY, _vC.y - tgtFootSoleOffset);
        }
        if (Number.isFinite(minFootY) && minFootY < 0.0) {
          rootGroup.position.y -= minFootY;
          rootGroup.updateMatrixWorld(true);
        }
      }

      // 3b. Step universal VRM 0.x / 1.0 SpringBone hair/skirt/sleeve Verlet physics in grounded world coords
      if (vrmSpringCtrl && window.GNMVrmSpringBone && window.GNMVrmSpringBone.stepSpringBones) {
        window.GNMVrmSpringBone.stepSpringBones(vrmSpringCtrl, f, motionRig.fps || 30);
      }

      if (boneMap.head) {
        boneMap.head.getWorldPosition(lastHeadPos);
      }

      // 4. Drive 51 ARKit / VRM facial blendshapes
      if (arkit && nAK > 0 && morphTargets.length > 0) {
        const aBase = f * nAK;
        for (const mt of morphTargets) {
          const inf = mt.mesh.morphTargetInfluences;
          for (let j = 0; j < inf.length; j++) inf[j] = 0;
          for (let k = 0; k < nAK; k++) {
            const idxs = mt.resolved[k];
            if (!idxs || !idxs.length) continue;
            const w = arkit[aBase + k];
            if (w <= 1e-4) continue;
            for (let m = 0; m < idxs.length; m++) {
              const ii = idxs[m];
              if (w > inf[ii]) inf[ii] = Math.min(1.0, w);
            }
          }
        }
        if (lookdevCtrl && window.GNMSkinLookdev) {
          window.GNMSkinLookdev.updateWrinkles(lookdevCtrl, arkit, aBase, arkitNameToIdx);
        }
      }
      void _mParent;
    }

    function setOverlayMode(isOverlay) {
      for (const rec of materialRecords) {
        const m = rec.mat;
        if (isOverlay && rec.alphaTest <= 0.01) {
          m.transparent = true;
          m.opacity = Math.min(rec.opacity, 0.78);
          // Keep depthWrite ON for opaque surfaces in overlay so inner eyes/mouth never X-ray through face!
          m.depthWrite = rec.transparent ? rec.depthWrite : true;
        } else {
          m.transparent = rec.transparent;
          m.opacity = rec.opacity;
          m.depthWrite = rec.depthWrite;
        }
      }
    }

    return {
      rootGroup,
      loadModel,
      setMotionRig,
      applyFrame,
      setOverlayMode,
      setVisible: (v) => { rootGroup.visible = Boolean(v); },
      getHeightCm: () => heightCm,
      getHeadWorldPos: () => lastHeadPos.clone(),
      disposeCurrentModel,
      hasModel: () => Boolean(modelPivot),
    };
  }

  window.GNMGlbDriver = { createDriver };
})();
