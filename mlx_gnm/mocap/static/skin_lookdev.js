/* Photorealistic Skin SSS, Studio PMREM Catchlights, Hair Sheen & Dynamic Expression Wrinkles for Three.js r134 */
(function () {
  let cachedEnvMap = null;
  let cachedNeutralTex = null;
  const wrinkleCache = {};

  function getNeutralNormalTex() {
    if (cachedNeutralTex) return cachedNeutralTex;
    const data = new Uint8Array([128, 128, 255, 255]);
    const tex = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    tex.encoding = THREE.LinearEncoding;
    tex.flipY = false;
    tex.needsUpdate = true;
    cachedNeutralTex = tex;
    return tex;
  }

  function loadWrinkleTex(url) {
    if (wrinkleCache[url]) return wrinkleCache[url];
    const loader = new THREE.TextureLoader();
    const tex = loader.load(url, (loaded) => {
      loaded.needsUpdate = true;
    });
    tex.encoding = THREE.LinearEncoding;
    tex.flipY = false;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    wrinkleCache[url] = tex;
    return tex;
  }

  function getStudioEnvMap(renderer) {
    if (cachedEnvMap) return cachedEnvMap;
    if (!renderer || typeof THREE.PMREMGenerator !== 'function') return null;
    try {
      const pmrem = new THREE.PMREMGenerator(renderer);
      pmrem.compileEquirectangularShader();
      const envScene = new THREE.Scene();
      envScene.background = new THREE.Color(0x282d35);

      const addPanel = (colorHex, intensity, pos, scale, lookAt) => {
        const geo = new THREE.PlaneGeometry(scale[0], scale[1]);
        const c = new THREE.Color(colorHex).multiplyScalar(intensity);
        const mat = new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide });
        const m = new THREE.Mesh(geo, mat);
        m.position.set(pos[0], pos[1], pos[2]);
        m.lookAt(lookAt[0], lookAt[1], lookAt[2]);
        envScene.add(m);
      };

      // Key warm-white studio softbox (creates crisp catchlights in cornea & tear-line!)
      addPanel(0xfff8ef, 3.8, [3.2, 3.8, 3.6], [2.4, 2.4], [0, 0, 0]);
      // Secondary eye catchlight fill card
      addPanel(0xeef5ff, 1.9, [-3.6, 2.4, 3.2], [3.2, 2.8], [0, 0, 0]);
      // Overhead soft silk canopy
      addPanel(0xf5f8fc, 1.4, [0, 5.2, 0.4], [5.5, 5.5], [0, 0, 0]);
      // Cool studio rim softbox behind shoulders
      addPanel(0xdceaff, 2.6, [-1.8, 3.0, -4.2], [3.6, 2.4], [0, 0, 0]);
      // Gentle warm bounce floor
      addPanel(0x524c48, 0.8, [0, -4.5, 0], [8.0, 8.0], [0, 0, 0]);

      const rt = pmrem.fromScene(envScene, 0.035);
      cachedEnvMap = rt.texture;
      pmrem.dispose();
      envScene.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) o.material.dispose();
      });
      return cachedEnvMap;
    } catch (err) {
      console.warn('GNMSkinLookdev PMREM init skipped:', err);
      return null;
    }
  }

  function ensureUv2(geo) {
    if (geo && geo.attributes && geo.attributes.uv && !geo.attributes.uv2) {
      geo.setAttribute('uv2', geo.attributes.uv);
    }
  }

  function enhanceAvatarLookdev(rootScene, renderer, modelUrl) {
    if (!rootScene) return null;
    let hasGnmHead = false;
    rootScene.traverse((o) => {
      if ((o.isMesh || o.isSkinnedMesh) && o.name === 'GNMFullHead') hasGnmHead = true;
    });
    if (!hasGnmHead) return null;

    const envMap = getStudioEnvMap(renderer);
    const isElon = String(modelUrl || '').toLowerCase().includes('elon_musk_suit_gnmhead');
    const smileTex = isElon ? loadWrinkleTex('/static/elon_wrinkle_smile.png') : getNeutralNormalTex();
    const frownTex = isElon ? loadWrinkleTex('/static/elon_wrinkle_frown.png') : getNeutralNormalTex();
    const uniforms = {
      uWrinkleSmile: { value: 0.0 },
      uWrinkleFrown: { value: 0.0 },
      tWrinkleSmile: { value: smileTex },
      tWrinkleFrown: { value: frownTex },
    };

    rootScene.traverse((o) => {
      if (!o.isMesh && !o.isSkinnedMesh) return;
      const orig = o.material;
      if (!orig || Array.isArray(orig)) return;
      const name = o.name || '';

      if (name === 'GNMFullHead') {
        ensureUv2(o.geometry);
        const phys = new THREE.MeshPhysicalMaterial({
          name: orig.name || 'GNMFullHeadPhysMat',
          map: orig.map || null,
          normalMap: orig.normalMap || null,
          normalScale: new THREE.Vector2(0.46, 0.46),
          roughnessMap: orig.roughnessMap || null,
          aoMap: orig.aoMap || orig.roughnessMap || null,
          aoMapIntensity: 0.72,
          roughness: 1.0,
          metalness: 0.0,
          clearcoat: 0.18,
          clearcoatRoughness: 0.34,
          clearcoatRoughnessMap: orig.roughnessMap || null,
          sheen: 0.24,
          sheenColor: new THREE.Color(0xf5d6c6),
          sheenRoughness: 0.74,
          envMap: envMap,
          envMapIntensity: 0.36,
          side: orig.side,
        });
        if (window.GNMHumanoitShaders && window.GNMHumanoitShaders.patchDermalSkinMaterial) {
          window.GNMHumanoitShaders.patchDermalSkinMaterial(phys, uniforms);
        }
        o.material = phys;
        if (orig.dispose) orig.dispose();
      } else if (name === 'ElonHair' || name === 'ElonHairCards') {
        const hPhys = new THREE.MeshPhysicalMaterial({
          name: orig.name || `${name}PhysMat`,
          map: orig.map || null,
          normalMap: orig.normalMap || null,
          normalScale: new THREE.Vector2(0.75, 0.75),
          roughnessMap: orig.roughnessMap || null,
          roughness: typeof orig.roughness === 'number' ? orig.roughness : 0.80,
          metalness: 0.0,
          sheen: 0.14,
          sheenColor: new THREE.Color(0x3f3127),
          sheenRoughness: 0.62,
          envMap: envMap,
          envMapIntensity: 0.15,
          alphaTest: orig.alphaTest > 0 ? orig.alphaTest : 0.42,
          transparent: false,
          depthWrite: true,
          side: THREE.DoubleSide,
        });
        if (window.GNMHumanoitShaders && window.GNMHumanoitShaders.patchAnisotropicHairMaterial) {
          window.GNMHumanoitShaders.patchAnisotropicHairMaterial(hPhys);
        }
        o.material = hPhys;
        if (orig.dispose) orig.dispose();
      } else if (name === 'GNMHeadCornea' || name === 'ElonTearLine') {
        const wet = new THREE.MeshPhysicalMaterial({
          name: orig.name || `${name}WetMat`,
          color: orig.color ? orig.color.clone() : new THREE.Color(0xffffff),
          roughness: 0.02,
          metalness: 0.0,
          clearcoat: 1.0,
          clearcoatRoughness: 0.02,
          envMap: envMap,
          envMapIntensity: name === 'GNMHeadCornea' ? 1.45 : 1.35,
          transparent: true,
          opacity: name === 'GNMHeadCornea' ? 0.06 : 0.22,
          depthWrite: false,
          side: name === 'ElonTearLine' ? THREE.DoubleSide : THREE.FrontSide,
        });
        if (name === 'GNMHeadCornea' && window.GNMHumanoitShaders && window.GNMHumanoitShaders.patchCorneaCatchlightMaterial) {
          window.GNMHumanoitShaders.patchCorneaCatchlightMaterial(wet);
        }
        o.material = wet;
        o.castShadow = false;
        if (orig.dispose) orig.dispose();
      } else if (name === 'GNMHeadEyes') {
        orig.envMap = envMap;
        orig.envMapIntensity = 0.58;
        orig.roughness = 0.14;
        if (window.GNMHumanoitShaders && window.GNMHumanoitShaders.patchOpticalEyeMaterial) {
          window.GNMHumanoitShaders.patchOpticalEyeMaterial(orig);
        }
        orig.needsUpdate = true;
      } else if (name === 'SuitBody') {
        ensureUv2(o.geometry);
        orig.envMap = envMap;
        orig.envMapIntensity = 0.28;
        orig.aoMap = orig.aoMap || orig.roughnessMap || null;
        if (orig.aoMap) orig.aoMapIntensity = 0.55;
        if (orig.normalMap) orig.normalScale = new THREE.Vector2(0.66, 0.66);
        if (window.GNMHumanoitShaders && window.GNMHumanoitShaders.patchSuitFabricMaterial) {
          window.GNMHumanoitShaders.patchSuitFabricMaterial(orig);
        }
        orig.needsUpdate = true;
      } else if (name === 'ElonEyelashes') {
        orig.roughness = 0.62;
        orig.envMap = envMap;
        orig.envMapIntensity = 0.25;
        orig.needsUpdate = true;
      }
    });

    return { uniforms };
  }

  function updateWrinkles(controller, arkitWeights, baseIdx, nameToIdx) {
    if (!controller || !controller.uniforms || !arkitWeights || !nameToIdx) return;
    const g = (nm) => {
      const i = nameToIdx[nm];
      return typeof i === 'number' ? arkitWeights[baseIdx + i] : 0.0;
    };
    const smile = Math.min(1.0, Math.max(0.0,
      0.55 * (g('mouthSmileLeft') + g('mouthSmileRight')) * 0.5 +
      0.55 * (g('cheekSquintLeft') + g('cheekSquintRight')) * 0.5
    ));
    const frown = Math.min(1.0, Math.max(0.0,
      0.60 * (g('browDownLeft') + g('browDownRight')) * 0.5 +
      0.60 * g('browInnerUp') +
      0.30 * (g('mouthPressLeft') + g('mouthPressRight')) * 0.5
    ));
    controller.uniforms.uWrinkleSmile.value = smile;
    controller.uniforms.uWrinkleFrown.value = frown;
  }

  // Real-time ForeArm/UpperArm Anti-Twist + Necktie & Suit-Coat Hem Inertial Spring Physics
  function createSecondaryPhysics(rootScene) {
    if (!rootScene) return null;
    const byName = {};
    rootScene.traverse((o) => {
      if (o && (o.isBone || o.type === 'Bone') && o.name) byName[o.name] = o;
    });
    // 1a) Upper-arm shoulder-cap anti-candy-wrapper decomposition:
    // Offloads 70% of upper-arm axial twist from shoulder cap (`Arm`) onto distal `ArmTwist`,
    // while premultiplying `ForeArm` by the exact same axial twist -> 0.000mm elbow/hand drift!
    const upperTwistPairs = [
      ['mixamorigLeftArmTwist', 'mixamorigLeftArm', 'mixamorigLeftForeArm', 0.85],
      ['mixamorigRightArmTwist', 'mixamorigRightArm', 'mixamorigRightForeArm', 0.85],
    ]
      .filter(([tw, p, c]) => byName[tw] && byName[p] && byName[c])
      .map(([tw, p, c, offload]) => {
        const pB = byName[p];
        const twB = byName[tw];
        const cB = byName[c];
        const axis = cB.position.clone();
        if (axis.lengthSq() < 1e-6) axis.set(0, 1, 0);
        axis.normalize();
        return {
          armBone: pB,
          twBone: twB,
          foreBone: cB,
          armRestQ: pB.quaternion.clone(),
          twRestQ: twB.quaternion.clone(),
          axis,
          offload,
        };
      });

    // 1b) Forearm pronation/supination twist (transform bone axis cleanly into child/twist local frames)
    const twistPairs = [
      ['mixamorigLeftForeArmTwist', 'mixamorigLeftForeArm', 'mixamorigLeftHand', 0.55],
      ['mixamorigRightForeArmTwist', 'mixamorigRightForeArm', 'mixamorigRightHand', 0.55],
    ]
      .filter(([tw, p, c]) => byName[tw] && byName[p] && byName[c])
      .map(([tw, p, c, ratio]) => {
        const twB = byName[tw];
        const cB = byName[c];
        const axisParent = cB.position.clone();
        if (axisParent.lengthSq() < 1e-6) axisParent.set(0, 1, 0);
        axisParent.normalize();
        const restQ = twB.quaternion.clone();
        const childRestQ = cB.quaternion.clone();
        const axisChild = axisParent.clone().applyQuaternion(childRestQ.clone().invert()).normalize();
        const axisTw = axisParent.clone().applyQuaternion(restQ.clone().invert()).normalize();
        return { twBone: twB, childBone: cB, restQ, childRestQ, axisChild, axisTw, ratio };
      });

    const tieBones = ['Sec_Tie_01', 'Sec_Tie_02', 'Sec_Tie_03']
      .filter((n) => byName[n])
      .map((n, idx) => ({
        bone: byName[n],
        restQ: byName[n].quaternion.clone(),
        gain: idx === 0 ? 0.45 : (idx === 1 ? 0.78 : 1.0),
      }));

    const coatBones = [
      ['Sec_CoatFront_L', +1, +1, 'mixamorigLeftUpLeg'],
      ['Sec_CoatFront_R', -1, +1, 'mixamorigRightUpLeg'],
      ['Sec_CoatBack_L', +1, -1, 'mixamorigLeftUpLeg'],
      ['Sec_CoatBack_R', -1, -1, 'mixamorigRightUpLeg'],
    ]
      .filter(([n]) => byName[n])
      .map(([n, sgnX, sgnZ, legNm]) => ({
        bone: byName[n],
        restQ: byName[n].quaternion.clone(),
        sgnX,
        sgnZ,
        legBone: byName[legNm] || null,
        legRestQ: byName[legNm] ? byName[legNm].quaternion.clone() : null,
      }));

    if (!upperTwistPairs.length && !twistPairs.length && !tieBones.length && !coatBones.length) return null;
    return {
      upperTwistPairs,
      twistPairs,
      tieBones,
      coatBones,
      spineBone: byName.mixamorigSpine2 || null,
      hipsBone: byName.mixamorigHips || null,
      lastFrame: -999,
      prevSpinePos: new THREE.Vector3(),
      prevSpineVel: new THREE.Vector3(),
      prevHipsPos: new THREE.Vector3(),
      prevHipsVel: new THREE.Vector3(),
      tieAng: new THREE.Vector2(0, 0),
      tieVel: new THREE.Vector2(0, 0),
      coatAng: new THREE.Vector2(0, 0),
      coatVel: new THREE.Vector2(0, 0),
      _qTmp: new THREE.Quaternion(),
      _qInv: new THREE.Quaternion(),
      _qDelta: new THREE.Quaternion(),
      _vA: new THREE.Vector3(),
      _vB: new THREE.Vector3(),
      _vC: new THREE.Vector3(),
      _eul: new THREE.Euler(0, 0, 0, 'XYZ'),
    };
  }

  function stepSecondaryPhysics(ctrl, frameIdx) {
    if (!ctrl) return;
    // 1a) Upper-arm shoulder-cap anti-twist: keeps tailored suit shoulder smooth when arms cross!
    for (let i = 0; i < (ctrl.upperTwistPairs ? ctrl.upperTwistPairs.length : 0); i++) {
      const ut = ctrl.upperTwistPairs[i];
      // Delta rotation of upper arm in Arm local space: q_delta = armRestQ^-1 * armQ
      const qd = ctrl._qInv.copy(ut.armRestQ).invert().multiply(ut.armBone.quaternion);
      const ax = ut.axis;
      const proj = qd.x * ax.x + qd.y * ax.y + qd.z * ax.z;
      const twQ = ctrl._qTmp.set(ax.x * proj, ax.y * proj, ax.z * proj, qd.w);
      if (twQ.lengthSq() > 1e-6) {
        twQ.normalize();
        const halfAng = Math.atan2(Math.sqrt(twQ.x * twQ.x + twQ.y * twQ.y + twQ.z * twQ.z), Math.abs(twQ.w));
        const sign = (twQ.x * ax.x + twQ.y * ax.y + twQ.z * ax.z) * (twQ.w >= 0 ? 1 : -1) >= 0 ? 1 : -1;
        const offAng = Math.max(-1.6, Math.min(1.6, 2.0 * halfAng * sign * ut.offload));
        // Remove offAng from upper-arm shoulder cap, compensate ForeArm on LEFT, apply to distal ArmTwist on LEFT
        ctrl._qDelta.setFromAxisAngle(ax, -offAng);
        ut.armBone.quaternion.multiply(ctrl._qDelta).normalize();
        ctrl._qDelta.setFromAxisAngle(ax, offAng);
        ut.foreBone.quaternion.premultiply(ctrl._qDelta).normalize();
        ut.twBone.quaternion.copy(ut.twRestQ).premultiply(ctrl._qDelta).normalize();
        ut.armBone.updateMatrixWorld(true);
      }
    }

    // 1b) Deterministic swing-twist forearm pronation anti-pinch in exact child/twist local frames
    for (let i = 0; i < ctrl.twistPairs.length; i++) {
      const tp = ctrl.twistPairs[i];
      const q = ctrl._qInv.copy(tp.childRestQ).invert().multiply(tp.childBone.quaternion);
      const axC = tp.axisChild;
      const proj = q.x * axC.x + q.y * axC.y + q.z * axC.z;
      const twQ = ctrl._qTmp.set(axC.x * proj, axC.y * proj, axC.z * proj, q.w);
      if (twQ.lengthSq() > 1e-6) {
        twQ.normalize();
        const halfAng = Math.atan2(Math.sqrt(twQ.x * twQ.x + twQ.y * twQ.y + twQ.z * twQ.z), Math.abs(twQ.w));
        const sign = (twQ.x * axC.x + twQ.y * axC.y + twQ.z * axC.z) * (twQ.w >= 0 ? 1 : -1) >= 0 ? 1 : -1;
        const clamped = Math.max(-0.95, Math.min(0.95, 2.0 * halfAng * sign * tp.ratio));
        ctrl._qDelta.setFromAxisAngle(tp.axisTw, clamped);
        tp.twBone.quaternion.copy(tp.restQ).multiply(ctrl._qDelta);
        tp.twBone.updateMatrixWorld(true);
      }
    }

    const dt = 1.0 / 30.0;
    const sequential = (frameIdx === ctrl.lastFrame + 1);
    const sameFrame = (frameIdx === ctrl.lastFrame);

    // 2) Tie 3-segment inertial spring + forward-tilt gravity drape (never clips backward into shirt!)
    if (ctrl.tieBones.length && ctrl.spineBone) {
      ctrl.spineBone.getWorldPosition(ctrl._vA);
      ctrl.spineBone.getWorldQuaternion(ctrl._qTmp);
      // Local chest forward/down in world space -> gravity pull when Elon leans forward (e.g. f355!)
      const chestFwd = ctrl._vB.set(0, 0, 1).applyQuaternion(ctrl._qTmp);
      const chestRight = ctrl._vC.set(1, 0, 0).applyQuaternion(ctrl._qTmp);
      const gravOut = Math.max(0.0, -chestFwd.y) * 0.24;
      const gravLat = (-chestRight.y) * 0.16;

      if (!sequential && !sameFrame) {
        ctrl.prevSpinePos.copy(ctrl._vA);
        ctrl.prevSpineVel.set(0, 0, 0);
        ctrl.tieAng.set(gravOut, gravLat);
        ctrl.tieVel.set(0, 0);
      } else if (sequential) {
        const vx = (ctrl._vA.x - ctrl.prevSpinePos.x) / dt;
        const vy = (ctrl._vA.y - ctrl.prevSpinePos.y) / dt;
        const vz = (ctrl._vA.z - ctrl.prevSpinePos.z) / dt;
        const ax = Math.max(-12, Math.min(12, (vx - ctrl.prevSpineVel.x) / dt));
        const az = Math.max(-12, Math.min(12, (vz - ctrl.prevSpineVel.z) / dt));
        ctrl.prevSpinePos.copy(ctrl._vA);
        ctrl.prevSpineVel.set(vx, vy, vz);
        const latAcc = ax * chestRight.x + az * chestRight.z;
        const fwdAcc = ax * chestFwd.x + az * chestFwd.z;
        const tgtOut = Math.max(-0.02, Math.min(0.24, gravOut - fwdAcc * 0.016));
        const tgtLat = Math.max(-0.20, Math.min(0.20, gravLat - latAcc * 0.020));
        const k = 95.0, c = 14.0;
        ctrl.tieVel.x += ((tgtOut - ctrl.tieAng.x) * k - ctrl.tieVel.x * c) * dt;
        ctrl.tieVel.y += ((tgtLat - ctrl.tieAng.y) * k - ctrl.tieVel.y * c) * dt;
        ctrl.tieAng.x = Math.max(-0.025, Math.min(0.24, ctrl.tieAng.x + ctrl.tieVel.x * dt));
        ctrl.tieAng.y = Math.max(-0.20, Math.min(0.20, ctrl.tieAng.y + ctrl.tieVel.y * dt));
      }
      for (let i = 0; i < ctrl.tieBones.length; i++) {
        const tb = ctrl.tieBones[i];
        ctrl._eul.set(-ctrl.tieAng.x * tb.gain, 0, ctrl.tieAng.y * tb.gain, 'XYZ');
        ctrl._qDelta.setFromEuler(ctrl._eul);
        tb.bone.quaternion.copy(tb.restQ).multiply(ctrl._qDelta);
        tb.bone.updateMatrixWorld(true);
      }
    }

    // 3) Suit jacket front/back hem inertial flare + thigh kick push-out
    if (ctrl.coatBones.length && ctrl.hipsBone) {
      ctrl.hipsBone.getWorldPosition(ctrl._vA);
      if (!sequential && !sameFrame) {
        ctrl.prevHipsPos.copy(ctrl._vA);
        ctrl.prevHipsVel.set(0, 0, 0);
        ctrl.coatAng.set(0, 0);
        ctrl.coatVel.set(0, 0);
      } else if (sequential) {
        const vx = (ctrl._vA.x - ctrl.prevHipsPos.x) / dt;
        const vy = (ctrl._vA.y - ctrl.prevHipsPos.y) / dt;
        const vz = (ctrl._vA.z - ctrl.prevHipsPos.z) / dt;
        const ax = Math.max(-12, Math.min(12, (vx - ctrl.prevHipsVel.x) / dt));
        const ay = Math.max(-12, Math.min(12, (vy - ctrl.prevHipsVel.y) / dt));
        ctrl.prevHipsPos.copy(ctrl._vA);
        ctrl.prevHipsVel.set(vx, vy, vz);
        const tgtFlare = Math.max(0.0, Math.min(0.22, -ay * 0.015 + Math.abs(ax) * 0.012));
        const tgtSway = Math.max(-0.16, Math.min(0.16, -ax * 0.018));
        const k = 85.0, c = 13.5;
        ctrl.coatVel.x += ((tgtFlare - ctrl.coatAng.x) * k - ctrl.coatVel.x * c) * dt;
        ctrl.coatVel.y += ((tgtSway - ctrl.coatAng.y) * k - ctrl.coatVel.y * c) * dt;
        ctrl.coatAng.x = Math.max(0.0, Math.min(0.22, ctrl.coatAng.x + ctrl.coatVel.x * dt));
        ctrl.coatAng.y = Math.max(-0.16, Math.min(0.16, ctrl.coatAng.y + ctrl.coatVel.y * dt));
      }
      for (let i = 0; i < ctrl.coatBones.length; i++) {
        const cb = ctrl.coatBones[i];
        let legPush = 0.0;
        if (cb.legBone && cb.legRestQ) {
          ctrl._qInv.copy(cb.legRestQ).invert().multiply(cb.legBone.quaternion);
          ctrl._eul.setFromQuaternion(ctrl._qInv, 'XYZ');
          // Forward thigh lift pushes front hem outward; backward leg swing pushes back hem outward
          legPush = cb.sgnZ > 0 ? Math.max(0, -ctrl._eul.x) * 0.25 : Math.max(0, ctrl._eul.x) * 0.22;
        }
        const flare = Math.min(0.24, ctrl.coatAng.x + legPush);
        const rx = -cb.sgnZ * flare;
        const rz = cb.sgnX * (flare * 0.35) + ctrl.coatAng.y;
        ctrl._eul.set(rx, 0, rz, 'XYZ');
        ctrl._qDelta.setFromEuler(ctrl._eul);
        cb.bone.quaternion.copy(cb.restQ).multiply(ctrl._qDelta);
        cb.bone.updateMatrixWorld(true);
      }
    }
    ctrl.lastFrame = frameIdx;
  }

  window.GNMSkinLookdev = { enhanceAvatarLookdev, updateWrinkles, createSecondaryPhysics, stepSecondaryPhysics };
})();
