/* Humanoit-Grade Real-Time WebGL Shaders for Three.js r134:
 *  1. d'Eon 6-Gaussian Pre-Integrated (cos θ × curvature) Skin Diffusion LUT + Dual-Lobe GGX + Vellus Fuzz
 *  2. Seamless Distance-Adaptive Micro-Pore & Worsted-Wool Twill Tiled Detail Normals (fwidth anti-aliased)
 *  3. Optical Eye Cornea: IOR 1.336 Refraction Parallax + Opposite-Side Iris Caustic + Upper-Lid Contact Shadow + Analytical Softbox Catchlight
 *  4. Kajiya-Kay Dual-Lobe Anisotropic Hair Specular (preserving opaque alpha=1.0 post-discard on alpha:true canvas)
 */
(function () {
  let cachedSssLut = null;
  let cachedMicroPore = null;
  let cachedWoolTile = null;

  // d'Eon et al., GPU Gems 3 Ch. 14 — 6 radial Gaussians skin reflectance profile
  function getDermalSSSLut() {
    if (cachedSssLut) return cachedSssLut;
    const profile = [
      [0.080, 0.233, 0.455, 0.649],
      [0.220, 0.100, 0.336, 0.344],
      [0.432, 0.118, 0.198, 0.000],
      [0.753, 0.113, 0.007, 0.007],
      [1.411, 0.358, 0.004, 0.000],
      [2.722, 0.078, 0.000, 0.000],
    ];
    const W = 129, H = 65;
    const data = new Uint8Array(W * H * 4);
    for (let j = 0; j < H; j++) {
      const u = j / (H - 1);
      const curvature = 1.5 * u * u;
      const samples = [];
      for (let p = 0; p < profile.length; p++) {
        const [sigma, cr, cg, cb] = profile[p];
        for (let i = -28; i <= 28; i++) {
          const t = i / 7.0;
          const ang = curvature * sigma * t;
          if (Math.abs(ang) > Math.PI) continue;
          samples.push([Math.cos(ang), Math.sin(ang), Math.exp(-0.5 * t * t), cr, cg, cb]);
        }
      }
      for (let i = 0; i < W; i++) {
        const cosine = (i * 2.0) / (W - 1) - 1.0;
        const sine = Math.sqrt(Math.max(0.0, 1.0 - cosine * cosine));
        let r = 0, g = 0, b = 0, rw = 0, gw = 0, bw = 0;
        const baseLam = Math.max(0.0, cosine);
        for (let s = 0; s < samples.length; s++) {
          const [cx, sy, w, a, c, d] = samples[s];
          const irr = w * (Math.max(0.0, cx * cosine + sy * sine) - baseLam);
          r += irr * a; g += irr * c; b += irr * d;
          rw += w * a; gw += w * c; bw += w * d;
        }
        const k = (j * W + i) * 4;
        // Encode signed delta in [-0.5, +0.5] -> [0, 255] for 100% hardware-filtered WebGL1/2 compatibility!
        const dr = rw > 1e-6 ? r / rw : 0;
        const dg = gw > 1e-6 ? g / gw : 0;
        const db = bw > 1e-6 ? b / bw : 0;
        data[k] = Math.max(0, Math.min(255, Math.round((0.5 + dr) * 255)));
        data[k + 1] = Math.max(0, Math.min(255, Math.round((0.5 + dg) * 255)));
        data[k + 2] = Math.max(0, Math.min(255, Math.round((0.5 + db) * 255)));
        data[k + 3] = 255;
      }
    }
    const tex = new THREE.DataTexture(data, W, H, THREE.RGBAFormat);
    tex.encoding = THREE.LinearEncoding;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    cachedSssLut = tex;
    return tex;
  }

  // Deterministic tileable micro-pore & dermal-cell heightfield -> (slopeX, slopeY, cavity, microRough)
  function getMicroPoreTile() {
    if (cachedMicroPore) return cachedMicroPore;
    const S = 256;
    const h = new Float32Array(S * S);
    // Deterministic Mulberry32 PRNG for reproducible seamless pore distribution
    let seed = 0x51a7c3d1;
    const rand = () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    // 1) Fine isotropic skin cellular texture (periodic cosines -> 100% seamless wrap!)
    const freqs = [
      [5, 3, 0.14], [-4, 7, 0.12], [9, -5, 0.10], [13, 11, 0.08],
      [-15, 8, 0.07], [19, -14, 0.06], [23, 17, 0.05], [-29, -21, 0.04],
    ];
    for (let y = 0; y < S; y++) {
      const fy = (y / S) * Math.PI * 2;
      for (let x = 0; x < S; x++) {
        const fx = (x / S) * Math.PI * 2;
        let v = 0;
        for (let k = 0; k < freqs.length; k++) {
          const [kx, ky, amp] = freqs[k];
          v += amp * Math.sin(fx * kx + fy * ky + k * 1.7);
        }
        h[y * S + x] = v * 0.45;
      }
    }
    // 2) 340 realistic concave sebaceous micro-pores with toroidal wrapping
    for (let p = 0; p < 340; p++) {
      const px = rand() * S;
      const py = rand() * S;
      const rad = 1.6 + rand() * 2.6;
      const depth = 0.55 + rand() * 0.65;
      const rInt = Math.ceil(rad * 2.2);
      for (let dy = -rInt; dy <= rInt; dy++) {
        const yy = ((Math.round(py) + dy) % S + S) % S;
        for (let dx = -rInt; dx <= rInt; dx++) {
          const xx = ((Math.round(px) + dx) % S + S) % S;
          const d2 = (dx * dx + dy * dy) / (rad * rad);
          if (d2 > 4.5) continue;
          // Crisp dimple pit with subtle raised rim (anatomical skin pore cross-section!)
          const pit = -depth * Math.exp(-d2 * 1.35) + 0.16 * depth * Math.exp(-Math.pow(Math.sqrt(d2) - 1.25, 2) * 3.5);
          h[yy * S + xx] += pit;
        }
      }
    }
    const data = new Uint8Array(S * S * 4);
    for (let y = 0; y < S; y++) {
      const ym = (y - 1 + S) % S, yp = (y + 1) % S;
      for (let x = 0; x < S; x++) {
        const xm = (x - 1 + S) % S, xp = (x + 1) % S;
        const gx = (h[y * S + xp] - h[y * S + xm]) * 0.95;
        const gy = (h[yp * S + x] - h[ym * S + x]) * 0.95;
        const cav = Math.max(0, Math.min(1, -h[y * S + x] * 0.55));
        const k = (y * S + x) * 4;
        data[k] = Math.max(0, Math.min(255, Math.round((0.5 - gx * 0.45) * 255)));
        data[k + 1] = Math.max(0, Math.min(255, Math.round((0.5 + gy * 0.45) * 255)));
        data[k + 2] = Math.round(cav * 255);
        data[k + 3] = Math.max(0, Math.min(255, Math.round((0.5 + h[y * S + x] * 0.25) * 255)));
      }
    }
    const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat);
    tex.encoding = THREE.LinearEncoding;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    cachedMicroPore = tex;
    return tex;
  }

  // Seamless 2/2 diagonal worsted-wool twill micro-normal tile for close-up tailored suit crispness
  function getWoolTwillTile() {
    if (cachedWoolTile) return cachedWoolTile;
    const S = 128;
    const h = new Float32Array(S * S);
    for (let y = 0; y < S; y++) {
      for (let x = 0; x < S; x++) {
        const diag = ((x + y) / S) * Math.PI * 2 * 16;
        const warp = (x / S) * Math.PI * 2 * 32;
        const weft = (y / S) * Math.PI * 2 * 32;
        h[y * S + x] = 0.52 * Math.sin(diag) + 0.26 * Math.sin(warp) * Math.cos(weft) + 0.14 * Math.cos(diag * 2.0);
      }
    }
    const data = new Uint8Array(S * S * 4);
    for (let y = 0; y < S; y++) {
      const ym = (y - 1 + S) % S, yp = (y + 1) % S;
      for (let x = 0; x < S; x++) {
        const xm = (x - 1 + S) % S, xp = (x + 1) % S;
        const gx = (h[y * S + xp] - h[y * S + xm]) * 0.65;
        const gy = (h[yp * S + x] - h[ym * S + x]) * 0.65;
        const k = (y * S + x) * 4;
        data[k] = Math.max(0, Math.min(255, Math.round((0.5 - gx * 0.45) * 255)));
        data[k + 1] = Math.max(0, Math.min(255, Math.round((0.5 + gy * 0.45) * 255)));
        data[k + 2] = 255;
        data[k + 3] = 255;
      }
    }
    const tex = new THREE.DataTexture(data, S, S, THREE.RGBAFormat);
    tex.encoding = THREE.LinearEncoding;
    tex.wrapS = THREE.RepeatWrapping;
    tex.wrapT = THREE.RepeatWrapping;
    tex.generateMipmaps = true;
    tex.minFilter = THREE.LinearMipmapLinearFilter;
    tex.magFilter = THREE.LinearFilter;
    tex.anisotropy = 4;
    tex.needsUpdate = true;
    cachedWoolTile = tex;
    return tex;
  }

  // 1) Dermal Skin Shader: Pre-Integrated 6-Gaussian Curvature SSS + Dual-Lobe GGX + Micro-Pore Tile + Live Dynamic Wrinkles
  function patchDermalSkinMaterial(phys, wrinkleUniforms) {
    const sssLut = getDermalSSSLut();
    const microTex = getMicroPoreTile();

    phys.onBeforeCompile = (shader) => {
      shader.uniforms.uWrinkleSmile = wrinkleUniforms.uWrinkleSmile;
      shader.uniforms.uWrinkleFrown = wrinkleUniforms.uWrinkleFrown;
      shader.uniforms.tWrinkleSmile = wrinkleUniforms.tWrinkleSmile;
      shader.uniforms.tWrinkleFrown = wrinkleUniforms.tWrinkleFrown;
      shader.uniforms.tDermalLut = { value: sssLut };
      shader.uniforms.tMicroPore = { value: microTex };

      shader.fragmentShader =
        `uniform float uWrinkleSmile;
        uniform float uWrinkleFrown;
        uniform sampler2D tWrinkleSmile;
        uniform sampler2D tWrinkleFrown;
        uniform sampler2D tDermalLut;
        uniform sampler2D tMicroPore;
        vec3 gnmMacroN;
        float gnmCurvature;
        float gnmMicroCavity;
        float gnmOilWeight;\n` + shader.fragmentShader;

      // Capture smooth geometric macro normal BEFORE normal-map perturbation (real dermis scatters across pores!)
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <normal_fragment_begin>',
        `#include <normal_fragment_begin>
        gnmMacroN = normalize(normal);
        gnmCurvature = clamp(length(fwidth(gnmMacroN)) / max(0.0005, length(fwidth(vViewPosition))) * 0.0115, 0.02, 1.35);
        gnmMicroCavity = 0.0;
        gnmOilWeight = 0.24;`
      );

      // Replace #include <normal_fragment_maps> directly (onBeforeCompile runs BEFORE include expansion in r134!)
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <normal_fragment_maps>',
        `#ifdef TANGENTSPACE_NORMALMAP
          vec3 mapN = texture2D( normalMap, vUv ).xyz * 2.0 - 1.0;
          mapN.xy *= normalScale;
          if ( uWrinkleSmile > 0.005 ) {
            vec3 wS = texture2D( tWrinkleSmile, vUv ).xyz * 2.0 - 1.0;
            mapN.xy += wS.xy * ( uWrinkleSmile * 0.56 );
          }
          if ( uWrinkleFrown > 0.005 ) {
            vec3 wF = texture2D( tWrinkleFrown, vUv ).xyz * 2.0 - 1.0;
            mapN.xy += wF.xy * ( uWrinkleFrown * 0.56 );
          }
          {
            float uvFoot = length( fwidth( vUv ) );
            float microFade = 1.0 - smoothstep( 0.0018, 0.0075, uvFoot );
            if ( microFade > 0.01 ) {
              vec4 mp = texture2D( tMicroPore, vUv * 36.0 );
              mapN.xy += ( mp.rg * 2.0 - 1.0 ) * ( 0.30 * microFade );
              gnmMicroCavity = mp.b * microFade;
            }
          }
          mapN = normalize( mapN );
          #ifdef USE_TANGENT
            normal = normalize( vTBN * mapN );
          #else
            normal = perturbNormal2Arb( - vViewPosition, normal, mapN, faceDirection );
          #endif
        #endif`
      );

      // Apply subtle micro-pore cavity occlusion & compute T-zone oil weight from roughnessFactor
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <roughnessmap_fragment>',
        `#include <roughnessmap_fragment>
        gnmOilWeight = clamp((0.68 - roughnessFactor) * 1.35, 0.10, 0.42);
        diffuseColor.rgb *= (1.0 - gnmMicroCavity * 0.11);`
      );

      // Override RE_Direct at GLOBAL scope right after #include <lights_physical_pars_fragment>!
      const dermalFn = `
      void RE_Direct_Dermal( const in IncidentLight directLight, const in GeometricContext geometry, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
        vec3 L = directLight.direction;
        vec3 N = geometry.normal;
        vec3 V = geometry.viewDir;
        float dotNL = saturate( dot( N, L ) );
        float macroNL = clamp( dot( gnmMacroN, L ), -1.0, 1.0 );
        float ndv = saturate( dot( gnmMacroN, V ) );

        // 1) Dual-Lobe GGX: broad dermal microfacet lobe + tighter sebum oil-film specular lobe
        vec3 specBroad = BRDF_GGX( L, V, N, material.specularColor, material.specularF90, material.roughness );
        vec3 specOil = BRDF_GGX( L, V, N, material.specularColor, material.specularF90, min( material.roughness, 0.27 ) );
        vec3 specCombined = mix( specBroad, specOil, gnmOilWeight );
        reflectedLight.directSpecular += ( dotNL * directLight.color ) * specCombined;

        #ifdef USE_CLEARCOAT
          float dotNLcc = saturate( dot( geometry.clearcoatNormal, L ) );
          clearcoatSpecular += ( dotNLcc * directLight.color ) * BRDF_GGX( L, V, geometry.clearcoatNormal, material.clearcoatF0, material.clearcoatF90, material.clearcoatRoughness );
        #endif
        #ifdef USE_SHEEN
          reflectedLight.directSpecular += ( dotNL * directLight.color ) * BRDF_Sheen( L, V, N, material.sheenColor, material.sheenRoughness );
        #endif

        // 2) d'Eon 6-Gaussian Pre-Integrated Skin Diffusion LUT lookup (cosine x curvature)
        float lutV = sqrt( clamp( gnmCurvature / 1.5, 0.0, 1.0 ) );
        vec3 sssDelta = texture2D( tDermalLut, vec2( macroNL * 0.5 + 0.5, lutV ) ).rgb - 0.5;
        vec3 sssDiff = max( vec3( 0.0 ), vec3( max( macroNL, 0.0 ) ) + sssDelta * 1.15 );
        vec3 finalDiff = mix( vec3( dotNL ), sssDiff, 0.72 );

        // 3) Subtle thin-tissue warm red back-scatter on ears, nostrils & grazing contours
        float backMask = pow( max( 0.0, -macroNL ), 1.7 ) * pow( 1.0 - ndv, 2.1 );
        vec3 trans = vec3( 0.94, 0.30, 0.16 ) * ( 0.22 * backMask * clamp( gnmCurvature * 1.2, 0.2, 1.0 ) );
        reflectedLight.directDiffuse += directLight.color * BRDF_Lambert( material.diffuseColor ) * ( finalDiff + trans );

        // 4) Fine facial vellus peach-fuzz grazing scatter
        float fuzz = pow( 1.0 - ndv, 3.2 ) * ( 0.16 + 0.84 * max( macroNL, 0.0 ) );
        reflectedLight.directSpecular += directLight.color * vec3( 1.0, 0.92, 0.86 ) * ( fuzz * 0.055 );
      }
      #undef RE_Direct
      #define RE_Direct RE_Direct_Dermal
      `;

      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_physical_pars_fragment>',
        '#include <lights_physical_pars_fragment>\n' + dermalFn
      );
    };
    phys.customProgramCacheKey = () => 'gnm_humanoit_dermal_v2';
  }

  // 2) Optical Eye Shader on GNMHeadEyes: IOR 1.336 Parallax + Opposite-Side Iris Caustic + Upper-Lid Contact Shadow
  function patchOpticalEyeMaterial(mat) {
    mat.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <map_fragment>',
        `#ifdef USE_MAP
          vec2 eUv = vUv;
          vec2 q = eUv - vec2(0.5, 0.5);
          float r = length(q);
          float inIris = 1.0 - smoothstep(0.30, 0.38, r);
          // Corneal dome IOR 1.336 refraction parallax: shifts iris gently opposite view angle inside dome!
          vec3 vDirEye = normalize(vViewPosition);
          vec2 refrShift = vec2(-vDirEye.x, vDirEye.y) * (0.042 * inIris * max(0.0, 1.0 - (r / 0.38) * (r / 0.38)));
          vec4 sampledDiffuseColor = texture2D(map, clamp(eUv + refrShift, 0.002, 0.998));
          // Upper-eyelid soft ambient contact shadow (eliminates CG wide-eyed white sclera!) + warm corners
          float lidShadow = mix(0.56, 1.0, smoothstep(0.14, 0.54, eUv.y));
          float botShadow = mix(0.84, 1.0, smoothstep(0.92, 0.62, eUv.y));
          float cornerPink = smoothstep(0.36, 0.50, r);
          sampledDiffuseColor.rgb *= (lidShadow * botShadow);
          sampledDiffuseColor.rgb *= mix(vec3(1.0), vec3(1.06, 0.91, 0.90), cornerPink * 0.55);
          diffuseColor *= sampledDiffuseColor;
        #endif`
      );

      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        {
          // Opposite-side corneal caustic crescent illuminating the recessed iris stroma!
          vec2 qC = vUv - vec2(0.5, 0.5);
          float rC = length(qC);
          float irisBand = exp(-pow((rC - 0.24) / 0.085, 2.0)) * smoothstep(0.11, 0.18, rC);
          #if NUM_DIR_LIGHTS > 0
            vec3 keyL = normalize(directionalLights[0].direction);
            vec2 keyXY = normalize(vec2(keyL.x, -keyL.y) + vec2(0.001));
            float oppArc = smoothstep(0.02, 0.58, -dot(normalize(qC + vec2(0.0001)), keyXY));
            float lidVis = smoothstep(0.16, 0.42, vUv.y);
            reflectedLight.directDiffuse += diffuseColor.rgb * directionalLights[0].color * (oppArc * irisBand * lidVis * 0.52);
          #endif
        }`
      );
    };
    mat.customProgramCacheKey = () => 'gnm_humanoit_optical_eye_v2';
  }

  // 3) Analytical Crisp Softbox + Side-Strip Catchlights on GNMHeadCornea (Humanoit cornea.js style!)
  function patchCorneaCatchlightMaterial(mat) {
    mat.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        {
          vec3 N_c = normalize(geometry.normal);
          vec3 V_c = normalize(geometry.viewDir);
          vec3 R_c = reflect(-V_c, N_c);
          float fresC = 0.03 + 0.97 * pow(1.0 - saturate(dot(N_c, V_c)), 5.0);
          vec3 glintSum = vec3(0.0);
          #if NUM_DIR_LIGHTS > 0
            vec3 L0 = normalize(directionalLights[0].direction);
            vec3 upW = vec3(0.0, 1.0, 0.0);
            vec3 rt0 = normalize(cross(upW, L0) + vec3(0.0001));
            vec3 up0 = cross(L0, rt0);
            vec2 pBox = vec2(dot(R_c, rt0), dot(R_c, up0));
            float face0 = smoothstep(0.55, 0.96, dot(R_c, L0));
            // Primary rectangular studio softbox + crisp vertical fill strip
            vec2 eBox = abs(pBox - vec2(0.0, -0.04)) - vec2(0.085, 0.055);
            float dBox = length(max(eBox, 0.0)) - 0.035;
            float softbox = 1.0 - smoothstep(-0.014, 0.022, dBox);
            float strip = exp(-pow((pBox.x + 0.19) / 0.024, 2.0)) * exp(-pow(pBox.y / 0.095, 2.0));
            glintSum += directionalLights[0].color * face0 * (softbox * 4.2 + strip * 1.8);
          #endif
          reflectedLight.directSpecular += glintSum * (0.28 + 0.72 * fresC);
        }`
      );
    };
    mat.customProgramCacheKey = () => 'gnm_humanoit_cornea_glint_v2';
  }

  // 4) Kajiya-Kay Dual-Lobe Anisotropic Hair Sheen + opaque alpha=1.0 post-discard (zero white outlines!)
  function patchAnisotropicHairMaterial(hPhys) {
    hPhys.onBeforeCompile = (shader) => {
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <alphatest_fragment>',
        '#include <alphatest_fragment>\n\tdiffuseColor.a = 1.0;'
      );
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        {
          vec3 N_h = normalize(geometry.normal);
          vec3 V_h = normalize(geometry.viewDir);
          // Approximate combed strand tangent flowing back-upward over crown
          vec3 T_raw = normalize(cross(N_h, vec3(1.0, 0.15, 0.0)));
          vec3 T1 = normalize(T_raw + N_h * 0.14);
          vec3 T2 = normalize(T_raw - N_h * 0.18);
          #if NUM_DIR_LIGHTS > 0
            vec3 L_h = normalize(directionalLights[0].direction);
            vec3 H_h = normalize(L_h + V_h);
            float nlH = saturate(dot(N_h, L_h));
            float th1 = dot(T1, H_h);
            float th2 = dot(T2, H_h);
            // Tight Marschner/Kajiya-Kay energy calibrated for dark espresso hair (prevents blonde washout!)
            float k1 = pow(sqrt(max(0.0, 1.0 - th1 * th1)), 150.0);
            float k2 = pow(sqrt(max(0.0, 1.0 - th2 * th2)), 58.0);
            vec3 hairTint = max(diffuseColor.rgb * 1.8, vec3(0.035, 0.024, 0.018));
            reflectedLight.directSpecular += directionalLights[0].color * nlH * (vec3(0.85, 0.80, 0.76) * k1 * 0.018 + hairTint * k2 * 0.12);
          #endif
        }`
      );
    };
    hPhys.customProgramCacheKey = () => 'gnm_humanoit_hair_kk_v2';
  }

  // 5) Tailored Suit Worsted-Wool Twill High-Frequency Tiled Detail + Subtle Velvet Sheen
  function patchSuitFabricMaterial(mat) {
    const woolTex = getWoolTwillTile();
    mat.onBeforeCompile = (shader) => {
      shader.uniforms.tWoolTwill = { value: woolTex };
      shader.fragmentShader = 'uniform sampler2D tWoolTwill;\n' + shader.fragmentShader;
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <normal_fragment_maps>',
        `#ifdef TANGENTSPACE_NORMALMAP
          vec3 mapN = texture2D( normalMap, vUv ).xyz * 2.0 - 1.0;
          mapN.xy *= normalScale;
          {
            float uvF = length( fwidth( vUv ) );
            float wFade = 1.0 - smoothstep( 0.0012, 0.0055, uvF );
            if ( wFade > 0.01 ) {
              vec2 tw = ( texture2D( tWoolTwill, vUv * 64.0 ).rg * 2.0 - 1.0 ) * ( 0.28 * wFade );
              mapN.xy += tw;
            }
          }
          mapN = normalize( mapN );
          #ifdef USE_TANGENT
            normal = normalize( vTBN * mapN );
          #else
            normal = perturbNormal2Arb( - vViewPosition, normal, mapN, faceDirection );
          #endif
        #endif`
      );
      shader.fragmentShader = shader.fragmentShader.replace(
        '#include <lights_fragment_end>',
        `#include <lights_fragment_end>
        {
          float ndvS = saturate(dot(normalize(geometry.normal), normalize(geometry.viewDir)));
          float woolSheen = pow(1.0 - ndvS, 3.0) * 0.09;
          reflectedLight.directSpecular += diffuseColor.rgb * woolSheen;
        }`
      );
    };
    mat.customProgramCacheKey = () => 'gnm_humanoit_wool_suit_v2';
  }

  window.GNMHumanoitShaders = {
    patchDermalSkinMaterial,
    patchOpticalEyeMaterial,
    patchCorneaCatchlightMaterial,
    patchAnisotropicHairMaterial,
    patchSuitFabricMaterial,
  };
})();
