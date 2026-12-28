/* Universal VRM 0.x (`secondaryAnimation`) & VRM 1.0 (`VRMC_springBone`) Real-Time Verlet Physics Driver
 * for Three.js r134 (`mlx-gnm-studio`).
 *
 * Drives hair strands, twintails, ribbons, furisode sleeves, skirts, and charms with sphere & capsule
 * body colliders, parent-before-child multi-link chains, and scrub/pause stability (zero GC per frame).
 */
(function () {
  const _vBonePos = new THREE.Vector3();
  const _vChildPos = new THREE.Vector3();
  const _vRestAxis = new THREE.Vector3();
  const _vInertia = new THREE.Vector3();
  const _vNextTail = new THREE.Vector3();
  const _vDir = new THREE.Vector3();
  const _vColA = new THREE.Vector3();
  const _vColB = new THREE.Vector3();
  const _vColSeg = new THREE.Vector3();
  const _vDiff = new THREE.Vector3();
  const _vScale = new THREE.Vector3();
  const _qParent = new THREE.Quaternion();
  const _qParentInv = new THREE.Quaternion();
  const _qRestWorld = new THREE.Quaternion();
  const _qDelta = new THREE.Quaternion();
  const _qNewWorld = new THREE.Quaternion();
  const _qLocal = new THREE.Quaternion();

  function buildNodeIndexMap(gltf) {
    const byIndex = new Map();
    const byName = new Map();
    const assoc = gltf && gltf.parser && gltf.parser.associations;
    const json = gltf && gltf.parser && gltf.parser.json;
    if (gltf && gltf.scene) {
      gltf.scene.traverse((o) => {
        if (assoc && assoc.has(o)) {
          const info = assoc.get(o);
          if (info && typeof info.nodes === 'number') byIndex.set(info.nodes, o);
        }
        if (o.name && (!byName.has(o.name) || o.isBone)) {
          byName.set(o.name, o);
        }
      });
    }
    return (nodeIdx) => {
      if (typeof nodeIdx !== 'number') return null;
      if (byIndex.has(nodeIdx)) return byIndex.get(nodeIdx);
      const nd = json && json.nodes && json.nodes[nodeIdx];
      return (nd && nd.name && byName.get(nd.name)) || null;
    };
  }

  function makeLink(bone, child, params, colliders) {
    bone.updateWorldMatrix(true, false);
    bone.getWorldPosition(_vBonePos);
    bone.getWorldQuaternion(_qRestWorld);

    let boneLen = 0.07;
    const boneAxisLocal = new THREE.Vector3(0, -1, 0);
    if (child) {
      child.updateWorldMatrix(true, false);
      child.getWorldPosition(_vChildPos);
      const worldVec = _vChildPos.clone().sub(_vBonePos);
      const len = worldVec.length();
      if (len > 1e-4) {
        boneLen = len;
        boneAxisLocal.copy(worldVec).divideScalar(len).applyQuaternion(_qRestWorld.clone().invert()).normalize();
      }
    } else if (bone.parent) {
      bone.parent.updateWorldMatrix(true, false);
      bone.parent.getWorldPosition(_vChildPos);
      const fromParent = _vBonePos.clone().sub(_vChildPos);
      const plen = fromParent.length();
      if (plen > 1e-4) {
        boneLen = Math.max(0.04, Math.min(0.11, plen));
        boneAxisLocal.copy(fromParent).divideScalar(plen).applyQuaternion(_qRestWorld.clone().invert()).normalize();
      }
    }

    const tailWorld = _vBonePos.clone().add(
      boneAxisLocal.clone().applyQuaternion(_qRestWorld).multiplyScalar(boneLen)
    );

    const gDir = new THREE.Vector3(
      Number(params.gx) || 0,
      params.gy !== undefined ? Number(params.gy) : -1,
      Number(params.gz) || 0
    );
    if (gDir.lengthSq() < 1e-6) gDir.set(0, -1, 0);
    else gDir.normalize();

    return {
      bone,
      restLocalQ: bone.quaternion.clone(),
      lastLocalQ: bone.quaternion.clone(),
      boneAxisLocal,
      boneLength: boneLen,
      prevTail: tailWorld.clone(),
      currTail: tailWorld.clone(),
      stiffness: Math.max(0.05, Math.min(8.0, Number(params.stiffness) || 1.0)),
      dragForce: Math.max(0.05, Math.min(0.95, Number(params.dragForce) || 0.4)),
      gravityPower: Math.max(0.0, Math.min(4.0, Number(params.gravityPower) || 0.0)),
      gravityDir: gDir,
      hitRadius: Math.max(0.0, Math.min(0.25, Number(params.hitRadius) || 0.02)),
      colliders,
    };
  }

  function parseVrm1(gltf, resolveNode, worldScale) {
    const sb = gltf.parser.json.extensions.VRMC_springBone;
    const rawCols = sb.colliders || [];
    const colList = rawCols.map((c) => {
      const node = resolveNode(c.node);
      if (!node || !c.shape) return null;
      if (c.shape.sphere) {
        const off = c.shape.sphere.offset || [0, 0, 0];
        return {
          type: 'sphere',
          node,
          offset: new THREE.Vector3(off[0] || 0, off[1] || 0, off[2] || 0),
          radius: (Number(c.shape.sphere.radius) || 0.05),
        };
      }
      if (c.shape.capsule) {
        const off = c.shape.capsule.offset || [0, 0, 0];
        const tail = c.shape.capsule.tail || [0, 0.1, 0];
        return {
          type: 'capsule',
          node,
          offset: new THREE.Vector3(off[0] || 0, off[1] || 0, off[2] || 0),
          tail: new THREE.Vector3(tail[0] || 0, tail[1] || 0, tail[2] || 0),
          radius: (Number(c.shape.capsule.radius) || 0.05),
        };
      }
      return null;
    });

    const colGroups = (sb.colliderGroups || []).map((cg) => {
      const out = [];
      for (const ci of (cg.colliders || [])) {
        if (colList[ci]) out.push(colList[ci]);
      }
      return out;
    });

    const links = [];
    const seenBones = new Set();
    for (const sp of (sb.springs || [])) {
      const joints = sp.joints || [];
      if (joints.length < 2) continue;
      const spCols = [];
      for (const cgi of (sp.colliderGroups || [])) {
        const g = colGroups[cgi];
        if (g) for (let k = 0; k < g.length; k++) spCols.push(g[k]);
      }
      for (let i = 0; i < joints.length - 1; i++) {
        const j0 = joints[i];
        const j1 = joints[i + 1];
        const b0 = resolveNode(j0.node);
        const b1 = resolveNode(j1.node);
        if (!b0 || !b1 || seenBones.has(b0)) continue;
        seenBones.add(b0);
        const gd = j0.gravityDir || [0, -1, 0];
        links.push(makeLink(b0, b1, {
          stiffness: j0.stiffness !== undefined ? j0.stiffness : 1.0,
          dragForce: j0.dragForce !== undefined ? j0.dragForce : 0.4,
          gravityPower: j0.gravityPower !== undefined ? j0.gravityPower : 0.0,
          gx: gd[0], gy: gd[1], gz: gd[2],
          hitRadius: (j0.hitRadius !== undefined ? j0.hitRadius : 0.02) * worldScale,
        }, spCols));
      }
    }
    return { links, version: 'vrm1', springCount: (sb.springs || []).length, colliderCount: rawCols.length };
  }

  function parseVrm0(gltf, resolveNode, worldScale) {
    const sec = gltf.parser.json.extensions.VRM.secondaryAnimation;
    const colGroups = (sec.colliderGroups || []).map((cg) => {
      const node = resolveNode(cg.node);
      if (!node) return [];
      const out = [];
      for (const c of (cg.colliders || [])) {
        const off = c.offset || {};
        // VRM 0.x stores collider offsets in Unity +Z-forward local coordinates; GLTFLoader negates Z on import
        out.push({
          type: 'sphere',
          node,
          offset: new THREE.Vector3(Number(off.x) || 0, Number(off.y) || 0, -(Number(off.z) || 0)),
          radius: Number(c.radius) || 0.05,
        });
      }
      return out;
    });

    const links = [];
    const seenBones = new Set();
    for (const bg of (sec.boneGroups || [])) {
      const spCols = [];
      for (const cgi of (bg.colliderGroups || [])) {
        const g = colGroups[cgi];
        if (g) for (let k = 0; k < g.length; k++) spCols.push(g[k]);
      }
      const gd = bg.gravityDir || { x: 0, y: -1, z: 0 };
      const params = {
        // VRM 0.x spec literally uses the misspelled key "stiffiness"
        stiffness: bg.stiffiness !== undefined ? bg.stiffiness : (bg.stiffness !== undefined ? bg.stiffness : 1.0),
        dragForce: bg.dragForce !== undefined ? bg.dragForce : 0.4,
        gravityPower: bg.gravityPower !== undefined ? bg.gravityPower : 0.0,
        gx: gd.x, gy: gd.y, gz: gd.z,
        hitRadius: (bg.hitRadius !== undefined ? bg.hitRadius : 0.02) * worldScale,
      };
      const addChain = (bone) => {
        if (!bone || seenBones.has(bone)) return;
        seenBones.add(bone);
        const childBones = (bone.children || []).filter((ch) => ch.isBone || (ch.children && ch.children.length > 0));
        if (childBones.length > 0) {
          links.push(makeLink(bone, childBones[0], params, spCols));
          for (const ch of childBones) addChain(ch);
        } else {
          links.push(makeLink(bone, null, params, spCols));
        }
      };
      for (const rootIdx of (bg.bones || [])) {
        const rootBone = resolveNode(rootIdx);
        if (rootBone) addChain(rootBone);
      }
    }
    return { links, version: 'vrm0', springCount: (sec.boneGroups || []).length, colliderCount: colGroups.reduce((a, b) => a + b.length, 0) };
  }

  function resolveColliders(tail, bonePos, boneLen, hitRadius, colliders) {
    if (!colliders || colliders.length === 0) return;
    for (let i = 0; i < colliders.length; i++) {
      const c = colliders[i];
      c.node.getWorldScale(_vScale);
      const sMax = Math.max(Math.abs(_vScale.x), Math.abs(_vScale.y), Math.abs(_vScale.z));
      const rSum = hitRadius + c.radius * sMax;
      if (rSum <= 1e-6) continue;

      _vColA.copy(c.offset).applyMatrix4(c.node.matrixWorld);
      if (c.type === 'capsule') {
        _vColB.copy(c.tail).applyMatrix4(c.node.matrixWorld);
        _vColSeg.copy(_vColB).sub(_vColA);
        const segLen2 = _vColSeg.lengthSq();
        if (segLen2 > 1e-8) {
          const t = Math.max(0.0, Math.min(1.0, _vDiff.copy(tail).sub(_vColA).dot(_vColSeg) / segLen2));
          _vColA.addScaledVector(_vColSeg, t);
        }
      }

      _vDiff.copy(tail).sub(_vColA);
      const d2 = _vDiff.lengthSq();
      if (d2 < rSum * rSum) {
        const d = Math.sqrt(Math.max(d2, 1e-10));
        if (d > 1e-5) {
          tail.copy(_vColA).addScaledVector(_vDiff, rSum / d);
        } else {
          tail.y += rSum;
        }
        // Re-enforce exact bone length after collision push-out
        _vDir.copy(tail).sub(bonePos);
        const dl = _vDir.length();
        if (dl > 1e-6) tail.copy(bonePos).addScaledVector(_vDir, boneLen / dl);
      }
    }
  }

  function createSpringBoneController(gltf, modelPivot) {
    const json = gltf && gltf.parser && gltf.parser.json;
    const exts = json && json.extensions;
    if (!exts) return null;

    const hasV1 = Boolean(exts.VRMC_springBone && exts.VRMC_springBone.springs && exts.VRMC_springBone.springs.length);
    const hasV0 = Boolean(exts.VRM && exts.VRM.secondaryAnimation && exts.VRM.secondaryAnimation.boneGroups && exts.VRM.secondaryAnimation.boneGroups.length);
    if (!hasV1 && !hasV0) return null;

    if (modelPivot) modelPivot.updateMatrixWorld(true);
    const worldScale = modelPivot ? Math.abs(modelPivot.scale.x || 1.0) : 1.0;
    const resolveNode = buildNodeIndexMap(gltf);
    const parsed = hasV1 ? parseVrm1(gltf, resolveNode, worldScale) : parseVrm0(gltf, resolveNode, worldScale);
    if (!parsed.links.length) return null;

    return {
      links: parsed.links,
      version: parsed.version,
      springCount: parsed.springCount,
      colliderCount: parsed.colliderCount,
      lastFrame: -999,
    };
  }

  function resetToRest(ctrl) {
    if (!ctrl || !ctrl.links) return;
    for (let i = 0; i < ctrl.links.length; i++) {
      const lk = ctrl.links[i];
      lk.bone.quaternion.copy(lk.restLocalQ);
      lk.bone.updateMatrixWorld(true);
      lk.bone.getWorldPosition(_vBonePos);
      lk.bone.getWorldQuaternion(_qRestWorld);
      _vRestAxis.copy(lk.boneAxisLocal).applyQuaternion(_qRestWorld);
      lk.currTail.copy(_vBonePos).addScaledVector(_vRestAxis, lk.boneLength);
      lk.prevTail.copy(lk.currTail);
      lk.lastLocalQ.copy(lk.restLocalQ);
    }
  }

  function stepSpringBones(ctrl, frameIdx, fps) {
    if (!ctrl || !ctrl.links || !ctrl.links.length) return;
    const links = ctrl.links;

    // Paused frame (e.g. user orbiting camera): keep exact last solved physics pose without advancing!
    if (frameIdx === ctrl.lastFrame) {
      for (let i = 0; i < links.length; i++) {
        links[i].bone.quaternion.copy(links[i].lastLocalQ);
        links[i].bone.updateMatrixWorld(true);
      }
      return;
    }

    const df = frameIdx - ctrl.lastFrame;
    if (ctrl.lastFrame < 0 || df < 0 || df > 4) {
      resetToRest(ctrl);
      ctrl.lastFrame = frameIdx;
      return;
    }
    ctrl.lastFrame = frameIdx;

    const dt = Math.min(0.05, Math.max(1 / 120, df / (fps || 30)));
    const substeps = 2;
    const subDt = dt / substeps;

    for (let s = 0; s < substeps; s++) {
      for (let i = 0; i < links.length; i++) {
        const lk = links[i];
        const parent = lk.bone.parent;
        if (!parent) continue;
        parent.updateWorldMatrix(true, false);
        parent.getWorldQuaternion(_qParent);
        lk.bone.quaternion.copy(lk.restLocalQ);
        lk.bone.updateMatrixWorld(true);
        lk.bone.getWorldPosition(_vBonePos);

        // Rest world orientation & rest bone axis
        _qRestWorld.copy(_qParent).multiply(lk.restLocalQ);
        _vRestAxis.copy(lk.boneAxisLocal).applyQuaternion(_qRestWorld).normalize();

        // Verlet step: inertia + stiffness pull toward rest + gravity
        _vInertia.copy(lk.currTail).sub(lk.prevTail).multiplyScalar(1.0 - lk.dragForce);
        // Clamp per-substep inertia so sudden dance whips never explode chains
        const maxInert = lk.boneLength * 0.65;
        if (_vInertia.lengthSq() > maxInert * maxInert) {
          _vInertia.setLength(maxInert);
        }

        _vNextTail.copy(lk.currTail)
          .add(_vInertia)
          .addScaledVector(_vRestAxis, lk.stiffness * subDt)
          .addScaledVector(lk.gravityDir, lk.gravityPower * subDt);

        // Enforce exact bone length
        _vDir.copy(_vNextTail).sub(_vBonePos);
        const dl = _vDir.length();
        if (dl > 1e-6) {
          _vNextTail.copy(_vBonePos).addScaledVector(_vDir, lk.boneLength / dl);
        } else {
          _vNextTail.copy(_vBonePos).addScaledVector(_vRestAxis, lk.boneLength);
        }

        // Push out of body/head/skirt sphere & capsule colliders
        resolveColliders(_vNextTail, _vBonePos, lk.boneLength, lk.hitRadius, lk.colliders);

        // Solve exact minimal swing rotation from rest axis -> solved tail direction
        _vDir.copy(_vNextTail).sub(_vBonePos);
        if (_vDir.lengthSq() > 1e-8) {
          _vDir.normalize();
          _qDelta.setFromUnitVectors(_vRestAxis, _vDir);
          _qNewWorld.copy(_qDelta).multiply(_qRestWorld);
          _qParentInv.copy(_qParent).invert();
          _qLocal.copy(_qParentInv).multiply(_qNewWorld).normalize();
          lk.bone.quaternion.copy(_qLocal);
          lk.lastLocalQ.copy(_qLocal);
        } else {
          lk.bone.quaternion.copy(lk.restLocalQ);
          lk.lastLocalQ.copy(lk.restLocalQ);
        }
        lk.bone.updateMatrixWorld(true);

        lk.prevTail.copy(lk.currTail);
        lk.currTail.copy(_vNextTail);
      }
    }
  }

  window.GNMVrmSpringBone = {
    createSpringBoneController,
    stepSpringBones,
    resetToRest,
  };
})();
