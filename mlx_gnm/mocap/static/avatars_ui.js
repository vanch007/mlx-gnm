/* Character Picker, Textured GLB/VRM/Humanoit Importer & Single-Photo 3D Avatar Creator UI */
(function () {
  const L = {
    zh: {
      btn_label: '原视频人物',
      modal_title: '🎭 选择驱动角色 · Humanoit / GLB / 照片建角',
      modal_sub: '直接驱动带皮肤服装贴图的 3D 人物（Humanoit / Mixamo / VRM），或传 1 张照片生成角色',
      tab_lib: '角色库切换',
      tab_glb: '+ 导入 Humanoit / GLB',
      tab_photo: '+ 照片生成角色',
      sec_textured: '✨ 带贴图 3D 人物（Humanoit / GLB / VRM）',
      sec_photoreal: '⚡ 写实数字人（Pure-MLX 3DGS / Humanoit）',
      sec_mio: '🎀 百夜二次元 · Mio（51 表情 + SpringBone）',
      sec_rina: '🎀 百夜二次元 · Rina（51 表情 + SpringBone）',
      sec_yura: '🎀 百夜二次元 · Yura（51 表情 + SpringBone）',
      sec_anime_other: '🌸 精选二次元 VRM',
      sec_builtin: '🧊 GNM 原生参数网格',
      sec_projects: '🎞 已导入视频体型互换（GNM 网格）',
      cat_all: '全部精品',
      cat_photoreal: '写实数字人',
      cat_mio: 'Mio',
      cat_rina: 'Rina',
      cat_yura: 'Yura',
      cat_anime_other: '其他 VRM',
      cat_gnm: 'GNM 网格',
      btn_back_source: '↩ 切回原视频网格',
      badge_active: '当前驱动',
      btn_use: '驱动当前动作',
      tag_source: '原视频',
      tag_builtin: '内置预设',
      tag_photo: '照片建模',
      tag_project: '项目人物',
      tag_body_fit: '全身拟合',
      tag_humanoit: 'Humanoit',
      tag_textured: '贴图角色',
      tag_arkit: 'ARKit 表情',
      dz_title: '拖拽 1 张全身照或正面人像到此处',
      dz_hint: '支持 JPG / PNG / WebP（自动提取 3D 脸型 + 全身骨架比例，约 5–12 秒）',
      glb_dz_title: '拖拽 Humanoit 导出的 .glb 或任意 .glb / .vrm 角色到此处',
      glb_dz_hint: '自动识别 UE5 MetaHuman / Mixamo / Godot / VRM 骨骼与 51 路 ARKit 面部表情（上限 150 MB）',
      lbl_name: '角色名称',
      lbl_glb_name: '角色名称（可选）',
      lbl_gender: '体型先验（近景/半身照时生效）',
      opt_auto: '自动',
      opt_male: '男性',
      opt_female: '女性',
      chk_body: '自动从全身照拟合身高与体型（SAM 3D Body MLX）',
      btn_create: '🚀 生成 3D 驱动角色',
      btn_creating: '正在提取 3D 人脸与骨架...',
      btn_upload_glb: '🚀 导入并驱动该贴图角色',
      btn_uploading_glb: '正在上传并解析骨骼...',
      btn_close: '关闭',
      btn_del_confirm: '确认删除?',
      err_no_file: '请先选择一张人物照片。',
      err_no_glb: '请先选择一个 .glb 或 .vrm 模型文件。',
      toast_switched: '已切换驱动角色：',
      toast_created: '角色创建成功并已驱动当前动作：',
      toast_glb_ok: '贴图角色导入成功并已驱动：',
      toast_deleted: '已删除角色',
    },
    en: {
      btn_label: 'Source Person',
      modal_title: '🎭 Driven Character · Humanoit / GLB / Photo Avatar',
      modal_sub: 'Drive textured 3D characters (Humanoit / Mixamo / VRM) or build a GNM avatar from 1 photo',
      tab_lib: 'Character Library',
      tab_glb: '+ Import Humanoit / GLB',
      tab_photo: '+ From 1 Photo',
      sec_textured: '✨ Textured 3D Characters (Humanoit / GLB / VRM)',
      sec_photoreal: '⚡ Photoreal Digital Humans (3DGS / Humanoit)',
      sec_mio: '🎀 Hyakuya Anime · Mio (51 ARKit + SpringBone)',
      sec_rina: '🎀 Hyakuya Anime · Rina (51 ARKit + SpringBone)',
      sec_yura: '🎀 Hyakuya Anime · Yura (51 ARKit + SpringBone)',
      sec_anime_other: '🌸 Featured Anime VRM',
      sec_builtin: '🧊 GNM Parametric Mesh',
      sec_projects: '🎞 Imported Video Body Swaps (GNM Mesh)',
      cat_all: 'All Curated',
      cat_photoreal: 'Photoreal',
      cat_mio: 'Mio',
      cat_rina: 'Rina',
      cat_yura: 'Yura',
      cat_anime_other: 'Other VRM',
      cat_gnm: 'GNM Mesh',
      btn_back_source: '↩ Source GNM Mesh',
      badge_active: 'Driving',
      btn_use: 'Use Character',
      tag_source: 'Source',
      tag_builtin: 'Preset',
      tag_photo: 'Photo 3D',
      tag_project: 'Project',
      tag_body_fit: 'Full-Body Fit',
      tag_humanoit: 'Humanoit',
      tag_textured: 'Textured',
      tag_arkit: 'ARKit Face',
      dz_title: 'Drop 1 full-body or portrait photo here',
      dz_hint: 'JPG / PNG / WebP (extracts 3D face + body proportions in ~5–12s)',
      glb_dz_title: 'Drop a Humanoit .glb or any .glb / .vrm character here',
      glb_dz_hint: 'Auto-detects UE5 MetaHuman / Mixamo / Godot / VRM rigs & 51 ARKit blendshapes (max 150 MB)',
      lbl_name: 'Character Name',
      lbl_glb_name: 'Character Name (optional)',
      lbl_gender: 'Body Prior (for headshot fallback)',
      opt_auto: 'Auto',
      opt_male: 'Male',
      opt_female: 'Female',
      chk_body: 'Fit body & height from full-body photo (SAM 3D Body)',
      btn_create: '🚀 Build 3D Character',
      btn_creating: 'Extracting 3D face & skeleton...',
      btn_upload_glb: '🚀 Import & Drive Textured Model',
      btn_uploading_glb: 'Uploading & parsing skeleton...',
      btn_close: 'Close',
      btn_del_confirm: 'Confirm?',
      err_no_file: 'Please select a photo first.',
      err_no_glb: 'Please select a .glb or .vrm file first.',
      toast_switched: 'Driving character: ',
      toast_created: 'Character built & active: ',
      toast_glb_ok: 'Textured character imported & active: ',
      toast_deleted: 'Deleted character',
    },
  };

  function curLang() {
    return (window.GNMStudio && window.GNMStudio.getLang) ? window.GNMStudio.getLang() : 'zh';
  }
  function tr(k) {
    const l = curLang();
    return (L[l] && L[l][k]) || L.zh[k] || k;
  }
  function escapeHtml(s) {
    return String(s || '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  let avatarsList = [];
  let activeCatFilter = 'all';
  let humanoitInfo = { dropDir: '', exportsDir: '', serverUrl: 'http://localhost:5848', online: false };
  let selectedPhoto = null;
  let photoUrl = null;
  let selectedGlb = null;
  let pendingDeleteId = null;

  const toastEl = document.createElement('div');
  toastEl.className = 'gnm-toast';
  document.body.appendChild(toastEl);
  let toastTimer = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('show'), 3800);
  }

  const root = document.createElement('div');
  root.innerHTML = `
    <div class="gnm-modal-backdrop" id="av-modal-backdrop">
      <div class="gnm-modal wide">
        <div class="gnm-modal-head">
          <div>
            <div class="gnm-modal-title" id="av-title"></div>
            <div class="gnm-modal-sub" id="av-sub"></div>
          </div>
          <button class="mini-btn" id="av-close">✕</button>
        </div>
        <div class="gnm-modal-body" style="gap:12px;">
          <div class="imp-mode-tabs" style="display:grid;grid-template-columns:repeat(3,1fr);">
            <button class="imp-mode-btn active" id="av-tab-lib"></button>
            <button class="imp-mode-btn" id="av-tab-glb"></button>
            <button class="imp-mode-btn" id="av-tab-photo"></button>
          </div>

          <div id="av-pane-lib" style="display:flex;flex-direction:column;gap:12px;">
            <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;">
              <div id="av-cat-pills" style="display:flex;gap:6px;flex-wrap:wrap;"></div>
              <span id="av-hum-status" style="font-weight:500;font-size:11px;color:var(--muted);"></span>
            </div>
            <div id="av-sections-wrap" style="display:flex;flex-direction:column;gap:14px;"></div>
          </div>

          <div id="av-pane-glb" style="display:none;flex-direction:column;gap:12px;">
            <div class="dropzone" id="av-glb-dropzone">
              <input type="file" id="av-glb-input" accept=".glb,.vrm,model/gltf-binary" />
              <div class="dz-icon">🧍</div>
              <div class="dz-title" id="av-glb-dz-title"></div>
              <div class="dz-hint" id="av-glb-dz-hint"></div>
            </div>
            <div class="vid-preview-row" id="av-glb-preview">
              <div style="width:52px;height:52px;border-radius:10px;background:rgba(14,165,233,0.14);display:flex;align-items:center;justify-content:center;font-size:24px;">🧊</div>
              <div class="vid-preview-meta">
                <div class="vid-preview-name" id="av-glb-preview-name"></div>
                <div class="vid-preview-sub" id="av-glb-preview-sub"></div>
              </div>
              <button class="mini-btn" id="av-clear-glb">✕</button>
            </div>
            <div class="imp-field">
              <label id="av-lbl-glb-name"></label>
              <input class="imp-input" id="av-glb-name" type="text" maxlength="48" placeholder="例如：Humanoit 女主 / 赛博角色" />
            </div>
            <div style="border-top:1px solid var(--border);padding-top:10px;display:flex;flex-direction:column;gap:8px;">
              <label style="font-size:11.5px;font-weight:600;color:var(--muted);" id="av-lbl-glb-url">🌐 或直接粘贴网上 .glb / .vrm 链接导入</label>
              <div style="display:flex;gap:8px;">
                <input class="imp-input" id="av-glb-url" type="url" placeholder="https://.../model.glb 或 .vrm" style="flex:1;" />
                <button class="mini-btn" id="av-btn-import-url" style="white-space:nowrap;padding:0 12px;font-weight:600;">拉取导入</button>
              </div>
            </div>
            <div style="padding:10px 12px;border-radius:10px;background:rgba(15,23,42,0.05);font-size:11.5px;line-height:1.6;color:var(--muted);" id="av-hum-guide"></div>
            <div class="imp-error-box" id="av-glb-error"></div>
          </div>

          <div id="av-pane-photo" style="display:none;flex-direction:column;gap:12px;">
            <div class="dropzone" id="av-dropzone">
              <input type="file" id="av-file-input" accept="image/jpeg,image/png,image/webp,image/bmp,.jpg,.jpeg,.png,.webp" />
              <div class="dz-icon">🧑</div>
              <div class="dz-title" id="av-dz-title"></div>
              <div class="dz-hint" id="av-dz-hint"></div>
            </div>
            <div class="vid-preview-row" id="av-preview-row">
              <img id="av-preview-img" style="width:72px;height:72px;object-fit:cover;border-radius:10px;" alt="" />
              <div class="vid-preview-meta">
                <div class="vid-preview-name" id="av-preview-name"></div>
                <div class="vid-preview-sub" id="av-preview-sub"></div>
              </div>
              <button class="mini-btn" id="av-clear-photo">✕</button>
            </div>
            <div class="imp-grid-2" style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
              <div class="imp-field">
                <label id="av-lbl-name"></label>
                <input class="imp-input" id="av-name" type="text" maxlength="48" placeholder="例如：马斯克 / 朋友" />
              </div>
              <div class="imp-field">
                <label id="av-lbl-gender"></label>
                <select class="imp-select" id="av-gender">
                  <option value="auto" id="av-g-auto"></option>
                  <option value="male" id="av-g-male"></option>
                  <option value="female" id="av-g-female"></option>
                </select>
              </div>
            </div>
            <label class="imp-check" style="justify-content:space-between;">
              <span id="av-chk-body"></span>
              <input type="checkbox" id="av-opt-body" checked />
            </label>
            <div class="imp-error-box" id="av-error"></div>
          </div>
        </div>
        <div class="gnm-modal-foot">
          <span style="font-size:11px;color:var(--muted);" id="av-count"></span>
          <div style="display:flex;gap:8px;">
            <button class="mini-btn" id="av-back-source" style="display:none;"></button>
            <button class="import-cta-btn" id="av-submit-glb" style="display:none;"></button>
            <button class="import-cta-btn" id="av-submit" style="display:none;"></button>
            <button class="mini-btn" id="av-close-foot"></button>
          </div>
        </div>
      </div>
    </div>
  `;
  document.body.appendChild(root);

  const $ = (id) => document.getElementById(id);
  const btnTrigger = $('btn-avatars');
  const btnName = $('btn-avatars-name');

  function activeAvatarId() {
    return (window.GNMStudio && window.GNMStudio.getAvatarId) ? window.GNMStudio.getAvatarId() : 'source';
  }

  function renderHumanoitBanner() {
    const stEl = $('av-hum-status');
    const guideEl = $('av-hum-guide');
    if (stEl) {
      if (humanoitInfo.online) {
        stEl.innerHTML = `<span style="color:#10b981;">●</span> Humanoit 本地在线 · <a href="${escapeHtml(humanoitInfo.serverUrl)}" target="_blank" rel="noopener" style="color:var(--accent);text-decoration:underline;">打开 ${escapeHtml(humanoitInfo.serverUrl)}</a>`;
      } else {
        stEl.innerHTML = `Humanoit (${escapeHtml(humanoitInfo.serverUrl)}) 离线`;
      }
    }
    if (guideEl) {
      const onlineHtml = humanoitInfo.online
        ? `<a href="${escapeHtml(humanoitInfo.serverUrl)}" target="_blank" rel="noopener" style="color:var(--accent);font-weight:600;">${escapeHtml(humanoitInfo.serverUrl)}</a>`
        : `<code>${escapeHtml(humanoitInfo.serverUrl)}</code>`;
      guideEl.innerHTML = curLang() === 'en'
        ? `<strong>Humanoit Bidirectional Workflow:</strong><br/>• Export <strong>Game Rig (.glb)</strong> from ${onlineHtml} and drop it above, or place directly into <code>${escapeHtml(humanoitInfo.dropDir)}</code> for instant hot-scan.<br/>• Click <strong>⬇ Humanoit Pack</strong> in the right panel to export MetaHuman Body GLB + ARKit Face CSV into <code>${escapeHtml(humanoitInfo.exportsDir)}</code>.`
        : `<strong>Humanoit 双向打通指引：</strong><br/>• <strong>角色回传：</strong>在 ${onlineHtml} 导出 <strong>Game Rig (.glb)</strong> 拖到上方导入，或直接放入热扫描目录 <code>${escapeHtml(humanoitInfo.dropDir)}</code> 自动显示。<br/>• <strong>动捕导出：</strong>在右侧点击 <strong>⬇ Humanoit 动捕包</strong>，自动生成 MetaHuman 身体 GLB + 251 通道面部 CSV 并落盘到 <code>${escapeHtml(humanoitInfo.exportsDir)}</code>。`;
    }
  }

  function syncLabels() {
    $('av-title').textContent = tr('modal_title');
    $('av-sub').textContent = tr('modal_sub');
    $('av-tab-lib').textContent = tr('tab_lib');
    $('av-tab-glb').textContent = tr('tab_glb');
    $('av-tab-photo').textContent = tr('tab_photo');
    $('av-back-source').textContent = tr('btn_back_source');
    $('av-dz-title').textContent = tr('dz_title');
    $('av-dz-hint').textContent = tr('dz_hint');
    $('av-glb-dz-title').textContent = tr('glb_dz_title');
    $('av-glb-dz-hint').textContent = tr('glb_dz_hint');
    $('av-lbl-name').textContent = tr('lbl_name');
    $('av-lbl-glb-name').textContent = tr('lbl_glb_name');
    $('av-lbl-gender').textContent = tr('lbl_gender');
    $('av-g-auto').textContent = tr('opt_auto');
    $('av-g-male').textContent = tr('opt_male');
    $('av-g-female').textContent = tr('opt_female');
    $('av-chk-body').textContent = tr('chk_body');
    $('av-submit').textContent = tr('btn_create');
    $('av-submit-glb').textContent = tr('btn_upload_glb');
    $('av-close-foot').textContent = tr('btn_close');
    if (activeAvatarId() === 'source' && btnName) btnName.textContent = tr('btn_label');
    renderHumanoitBanner();
    renderLists();
  }

  function cardHtml(a) {
    const isAct = a.id === activeAvatarId();
    const isGs = a.render_mode === 'gs3d';
    const isExt = a.render_mode === 'glb' || isGs;
    const isProj = a.category === 'project';
    const thumbUrl = isExt
      ? (a.thumb_url || (a.has_thumb ? `/api/avatars/external/${encodeURIComponent(a.id)}/thumb?t=${encodeURIComponent(a.created_at || '')}` : ''))
      : (a.has_thumb
          ? (isProj
              ? `/api/projects/${encodeURIComponent(a.project_id)}/thumb`
              : `/api/avatars/${encodeURIComponent(a.id)}/thumb?t=${encodeURIComponent(a.created_at || '')}`)
          : '');
    let fallbackIcon = '🎭';
    if (a.category === 'source') fallbackIcon = '🎞';
    else if (isGs) fallbackIcon = '✨';
    else if (a.category === 'humanoit') fallbackIcon = '💎';
    else if (isExt) fallbackIcon = a.is_vrm ? '🌸' : '🧍';

    const fbStyle = isExt ? 'font-size:34px;background:linear-gradient(135deg,rgba(14,165,233,0.16),rgba(168,85,247,0.14));' : '';
    const thumbHtml = thumbUrl
      ? `<img src="${thumbUrl}" style="object-position:50% 18%;" alt="${escapeHtml(a.name)}" loading="lazy" />`
      : `<div class="proj-thumb-fallback" style="${fbStyle}">${fallbackIcon}</div>`;

    const tags = [];
    if (isGs) tags.push(`<span class="proj-tag" style="background:rgba(168,85,247,0.18);color:#c084fc;">3DGS · Pure MLX</span>`);
    else if (a.category === 'humanoit') tags.push(`<span class="proj-tag" style="background:rgba(14,165,233,0.14);color:var(--accent);">${tr('tag_humanoit')}</span>`);
    else if (isExt) tags.push(`<span class="proj-tag" style="background:rgba(16,185,129,0.14);color:#059669;">${tr('tag_textured')}</span>`);
    else if (a.category === 'source') tags.push(`<span class="proj-tag">${tr('tag_source')}</span>`);
    else if (a.category === 'builtin') tags.push(`<span class="proj-tag">${tr('tag_builtin')}</span>`);
    else if (a.category === 'photo') tags.push(`<span class="proj-tag">${tr('tag_photo')}</span>`);
    else if (isProj) tags.push(`<span class="proj-tag">${tr('tag_project')}</span>`);

    if (isExt && a.rig_profile) tags.push(`<span class="proj-tag">${escapeHtml(a.rig_profile)}</span>`);
    if (isGs && a.has_face_rig) tags.push(`<span class="proj-tag" style="background:rgba(16,185,129,0.16);color:#10b981;">383D GNM Face</span>`);
    if (isExt && a.has_arkit_morphs) tags.push(`<span class="proj-tag">${tr('tag_arkit')}</span>`);
    else if (isExt && a.has_vrm_expressions) tags.push(`<span class="proj-tag" style="background:rgba(236,72,153,0.14);color:#ec4899;">VRM 表情</span>`);
    if (isExt && a.spring_bone_count > 0) tags.push(`<span class="proj-tag" style="background:rgba(14,165,233,0.14);color:#38bdf8;">SpringBone ${a.spring_bone_count}</span>`);
    if (!isExt && a.body_fitted) tags.push(`<span class="proj-tag">${tr('tag_body_fit')}</span>`);
    if (!isExt && a.face_rmse_px != null) tags.push(`<span class="proj-tag">${a.face_rmse_px} px</span>`);

    const metaText = isGs
      ? `${Math.round((a.splat_count || 0) / 1000)}K Splats · SH${a.sh_degree ?? 2}${a.has_face_rig ? ' · 383D 表情' : ''} · ${(a.file_mb || 0).toFixed(1)} MB`
      : (isExt
        ? `${a.joint_count || 0} 骨 · ${a.morph_target_count || 0} 表情 · ${(a.file_mb || 0).toFixed(1)} MB`
        : (a.height_cm ? `${a.height_cm} cm` : (a.category === 'source' ? (curLang() === 'en' ? 'Original dancer' : '当前视频原始身份') : '')));

    const canDelete = (a.category === 'photo') || (isExt && !a.builtin);
    const delBtn = canDelete
      ? `<button class="mini-btn proj-del-btn" data-act="delete" data-aid="${escapeHtml(a.id)}">${pendingDeleteId === a.id ? tr('btn_del_confirm') : '🗑'}</button>`
      : '';

    return `
      <div class="proj-card ${isAct ? 'active' : ''}" data-aid="${escapeHtml(a.id)}">
        <div class="proj-thumb-box" data-act="use" data-aid="${escapeHtml(a.id)}" data-name="${escapeHtml(a.name)}">
          ${thumbHtml}
          ${isAct ? `<span class="proj-active-tag">${tr('badge_active')}</span>` : ''}
        </div>
        <div class="proj-card-body">
          <div class="proj-card-name" title="${escapeHtml(a.name)}">${escapeHtml(a.name)}</div>
          <div class="proj-card-meta">${escapeHtml(metaText)}</div>
          <div class="proj-card-tags">${tags.join('')}</div>
          <div class="proj-card-actions">
            <button class="${isAct ? 'mini-btn active' : 'mini-btn'}" data-act="use" data-aid="${escapeHtml(a.id)}" data-name="${escapeHtml(a.name)}">
              ${isAct ? tr('badge_active') : tr('btn_use')}
            </button>
            ${delBtn}
          </div>
        </div>
      </div>
    `;
  }

  function inferGroup(a) {
    if (a.group) return a.group;
    if (a.render_mode === 'gs3d' || a.category === 'humanoit') return 'photoreal';
    const aid = String(a.id || '').toLowerCase();
    if (aid.startsWith('piko_mio')) return 'anime_mio';
    if (aid.startsWith('piko_rina')) return 'anime_rina';
    if (aid.startsWith('piko_yura')) return 'anime_yura';
    if (a.render_mode === 'glb') return a.is_vrm ? 'anime_other' : 'photoreal';
    return 'gnm';
  }

  function renderLists() {
    const pillsEl = $('av-cat-pills');
    const secWrap = $('av-sections-wrap');
    if (!pillsEl || !secWrap) return;

    const groups = {
      photoreal: [],
      anime_mio: [],
      anime_rina: [],
      anime_yura: [],
      anime_other: [],
      gnm_main: [],
      gnm_proj: [],
    };
    for (const a of avatarsList) {
      const g = inferGroup(a);
      if (g === 'gnm') {
        if (a.category === 'project') groups.gnm_proj.push(a);
        else groups.gnm_main.push(a);
      } else if (groups[g]) {
        groups[g].push(a);
      }
    }
    const curatedCount =
      groups.photoreal.length +
      groups.anime_mio.length +
      groups.anime_rina.length +
      groups.anime_yura.length +
      groups.anime_other.length;
    const gnmCount = groups.gnm_main.length + groups.gnm_proj.length;

    const pillDefs = [
      ['all', tr('cat_all'), curatedCount],
      ['photoreal', tr('cat_photoreal'), groups.photoreal.length],
      ['anime_mio', tr('cat_mio'), groups.anime_mio.length],
      ['anime_rina', tr('cat_rina'), groups.anime_rina.length],
      ['anime_yura', tr('cat_yura'), groups.anime_yura.length],
      ['anime_other', tr('cat_anime_other'), groups.anime_other.length],
      ['gnm', tr('cat_gnm'), gnmCount],
    ].filter(([, , cnt]) => cnt > 0);

    if (!pillDefs.some(([k]) => k === activeCatFilter)) activeCatFilter = 'all';
    pillsEl.innerHTML = pillDefs
      .map(([k, lbl, cnt]) => `<button class="mini-btn ${activeCatFilter === k ? 'active' : ''}" data-cat="${k}" style="padding:4px 10px;font-size:11.5px;">${escapeHtml(lbl)} <span style="opacity:0.72;">${cnt}</span></button>`)
      .join('');

    const secBlocks = [];
    const pushSec = (title, items, accent = false) => {
      if (!items.length) return;
      const col = accent ? 'var(--accent)' : 'var(--muted)';
      const fw = accent ? '700' : '600';
      secBlocks.push(
        `<div>
          <div style="font-size:11.5px;font-weight:${fw};color:${col};margin-bottom:8px;">${escapeHtml(title)} <span style="opacity:0.65;font-weight:500;">(${items.length})</span></div>
          <div class="proj-list">${items.map(cardHtml).join('')}</div>
        </div>`
      );
    };

    if (activeCatFilter === 'all' || activeCatFilter === 'photoreal') pushSec(tr('sec_photoreal'), groups.photoreal, true);
    if (activeCatFilter === 'all' || activeCatFilter === 'anime_mio') pushSec(tr('sec_mio'), groups.anime_mio, false);
    if (activeCatFilter === 'all' || activeCatFilter === 'anime_rina') pushSec(tr('sec_rina'), groups.anime_rina, false);
    if (activeCatFilter === 'all' || activeCatFilter === 'anime_yura') pushSec(tr('sec_yura'), groups.anime_yura, false);
    if (activeCatFilter === 'all' || activeCatFilter === 'anime_other') pushSec(tr('sec_anime_other'), groups.anime_other, false);
    if (activeCatFilter === 'gnm') {
      pushSec(tr('sec_builtin'), groups.gnm_main, true);
      pushSec(tr('sec_projects'), groups.gnm_proj, false);
    }
    secWrap.innerHTML = secBlocks.join('');

    const backBtn = $('av-back-source');
    if (backBtn) backBtn.style.display = (activeAvatarId() !== 'source') ? '' : 'none';
    $('av-count').textContent = curLang() === 'en'
      ? `${curatedCount} curated 3D avatar(s) · ${gnmCount} GNM mesh`
      : `精选 3D 角色 ${curatedCount} 个 · GNM 网格 ${gnmCount} 个`;
  }

  async function refreshAvatars() {
    const resp = await fetch('/api/avatars');
    if (!resp.ok) return;
    const data = await resp.json();
    avatarsList = data.avatars || [];
    humanoitInfo = {
      dropDir: data.humanoit_drop_dir || '',
      exportsDir: data.humanoit_exports_dir || '',
      serverUrl: data.humanoit_server_url || 'http://localhost:5848',
      online: Boolean(data.humanoit_online),
    };
    renderHumanoitBanner();
    renderLists();
  }

  function switchTab(tab) {
    $('av-tab-lib').classList.toggle('active', tab === 'lib');
    $('av-tab-glb').classList.toggle('active', tab === 'glb');
    $('av-tab-photo').classList.toggle('active', tab === 'photo');
    $('av-pane-lib').style.display = tab === 'lib' ? 'flex' : 'none';
    $('av-pane-glb').style.display = tab === 'glb' ? 'flex' : 'none';
    $('av-pane-photo').style.display = tab === 'photo' ? 'flex' : 'none';
    $('av-submit-glb').style.display = tab === 'glb' ? '' : 'none';
    $('av-submit').style.display = tab === 'photo' ? '' : 'none';
  }

  function openModal() {
    pendingDeleteId = null;
    switchTab('lib');
    refreshAvatars();
    $('av-modal-backdrop').classList.add('open');
  }
  function closeModal() {
    $('av-modal-backdrop').classList.remove('open');
  }

  async function handleCardClick(ev) {
    const btn = ev.target.closest('[data-act]');
    if (!btn) return;
    const act = btn.dataset.act;
    const aid = btn.dataset.aid;
    const meta = avatarsList.find(x => x.id === aid) || null;
    const name = (meta && meta.name) || btn.dataset.name || aid;
    if (act === 'use') {
      closeModal();
      try {
        if (window.GNMStudio && window.GNMStudio.setAvatar) {
          await window.GNMStudio.setAvatar(aid, aid === 'source' ? tr('btn_label') : name, meta);
        }
        renderLists();
        showToast(`${tr('toast_switched')}${name}`);
      } catch (err) {
        showToast(`加载失败: ${err.message}`);
      }
    } else if (act === 'delete') {
      if (pendingDeleteId !== aid) {
        pendingDeleteId = aid;
        renderLists();
        return;
      }
      pendingDeleteId = null;
      const resp = await fetch(`/api/avatars/${encodeURIComponent(aid)}`, { method: 'DELETE' });
      if (resp.ok) {
        if (activeAvatarId() === aid && window.GNMStudio && window.GNMStudio.setAvatar) {
          window.GNMStudio.setAvatar('source', tr('btn_label'), null);
        }
        await refreshAvatars();
        showToast(tr('toast_deleted'));
      }
    }
  }

  function setErr(id, msg) {
    const el = $(id);
    el.textContent = msg || '';
    el.classList.toggle('show', Boolean(msg));
  }

  function handlePhoto(file) {
    if (!file) return;
    selectedPhoto = file;
    setErr('av-error', '');
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    photoUrl = URL.createObjectURL(file);
    $('av-preview-img').src = photoUrl;
    $('av-preview-name').textContent = file.name;
    $('av-preview-sub').textContent = `${(file.size / 1024).toFixed(0)} KB`;
    $('av-preview-row').classList.add('show');
    if (!$('av-name').value.trim()) {
      $('av-name').value = file.name.replace(/\.[^.]+$/, '').slice(0, 32);
    }
  }

  function handleGlb(file) {
    if (!file) return;
    selectedGlb = file;
    setErr('av-glb-error', '');
    $('av-glb-preview-name').textContent = file.name;
    $('av-glb-preview-sub').textContent = `${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    $('av-glb-preview').classList.add('show');
    if (!$('av-glb-name').value.trim()) {
      $('av-glb-name').value = file.name.replace(/\.[^.]+$/, '').slice(0, 32);
    }
  }

  $('av-sections-wrap').addEventListener('click', handleCardClick);
  $('av-cat-pills').addEventListener('click', (ev) => {
    const btn = ev.target.closest('[data-cat]');
    if (!btn) return;
    activeCatFilter = btn.dataset.cat || 'all';
    renderLists();
  });
  $('av-back-source').addEventListener('click', async () => {
    closeModal();
    if (window.GNMStudio && window.GNMStudio.setAvatar) {
      await window.GNMStudio.setAvatar('source', tr('btn_label'), null);
    }
    renderLists();
    showToast(`${tr('toast_switched')}${tr('btn_label')}`);
  });
  $('av-tab-lib').addEventListener('click', () => switchTab('lib'));
  $('av-tab-glb').addEventListener('click', () => switchTab('glb'));
  $('av-tab-photo').addEventListener('click', () => switchTab('photo'));
  $('av-close').addEventListener('click', closeModal);
  $('av-close-foot').addEventListener('click', closeModal);
  $('av-modal-backdrop').addEventListener('click', (e) => { if (e.target === e.currentTarget) closeModal(); });
  if (btnTrigger) btnTrigger.addEventListener('click', openModal);

  const dz = $('av-dropzone');
  const fi = $('av-file-input');
  fi.addEventListener('change', () => { if (fi.files && fi.files[0]) handlePhoto(fi.files[0]); });
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault(); dz.classList.remove('dragover');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) handlePhoto(e.dataTransfer.files[0]);
  });
  $('av-clear-photo').addEventListener('click', () => {
    selectedPhoto = null; fi.value = ''; $('av-preview-row').classList.remove('show');
  });

  const gdz = $('av-glb-dropzone');
  const gfi = $('av-glb-input');
  gfi.addEventListener('change', () => { if (gfi.files && gfi.files[0]) handleGlb(gfi.files[0]); });
  gdz.addEventListener('dragover', (e) => { e.preventDefault(); gdz.classList.add('dragover'); });
  gdz.addEventListener('dragleave', () => gdz.classList.remove('dragover'));
  gdz.addEventListener('drop', (e) => {
    e.preventDefault(); gdz.classList.remove('dragover');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) handleGlb(e.dataTransfer.files[0]);
  });
  $('av-clear-glb').addEventListener('click', () => {
    selectedGlb = null; gfi.value = ''; $('av-glb-preview').classList.remove('show');
  });

  $('av-btn-import-url').addEventListener('click', async () => {
    setErr('av-glb-error', '');
    const url = $('av-glb-url').value.trim();
    if (!url || !/^https?:\/\//i.test(url)) {
      setErr('av-glb-error', curLang() === 'en' ? 'Please paste a valid http(s) .glb / .vrm URL.' : '请粘贴以 http:// 或 https:// 开头的 .glb / .vrm 链接。');
      return;
    }
    const name = $('av-glb-name').value.trim();
    const btn = $('av-btn-import-url');
    btn.disabled = true; btn.textContent = curLang() === 'en' ? 'Downloading...' : '下载中...';
    try {
      const resp = await fetch('/api/avatars/import_url', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ url, name }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.avatar) throw new Error(data.error || `HTTP ${resp.status}`);
      $('av-glb-url').value = ''; $('av-glb-name').value = '';
      await refreshAvatars();
      closeModal();
      if (window.GNMStudio && window.GNMStudio.setAvatar) {
        await window.GNMStudio.setAvatar(data.avatar.id, data.avatar.name, data.avatar);
      }
      showToast(`${tr('toast_glb_ok')}${data.avatar.name} (${data.avatar.rig_profile})`);
    } catch (err) {
      setErr('av-glb-error', err.message);
    } finally {
      btn.disabled = false; btn.textContent = curLang() === 'en' ? 'Fetch' : '拉取导入';
    }
  });

  $('av-submit-glb').addEventListener('click', async () => {
    setErr('av-glb-error', '');
    if (!selectedGlb) { setErr('av-glb-error', tr('err_no_glb')); return; }
    const name = $('av-glb-name').value.trim() || selectedGlb.name.replace(/\.[^.]+$/, '');
    const btn = $('av-submit-glb');
    btn.disabled = true; btn.textContent = tr('btn_uploading_glb');
    try {
      const qs = new URLSearchParams({ filename: selectedGlb.name, name });
      const resp = await fetch(`/api/avatars/upload_glb?${qs.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': 'model/gltf-binary' },
        body: selectedGlb,
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.avatar) throw new Error(data.error || `HTTP ${resp.status}`);
      selectedGlb = null; gfi.value = ''; $('av-glb-name').value = '';
      $('av-glb-preview').classList.remove('show');
      await refreshAvatars();
      closeModal();
      if (window.GNMStudio && window.GNMStudio.setAvatar) {
        await window.GNMStudio.setAvatar(data.avatar.id, data.avatar.name, data.avatar);
      }
      showToast(`${tr('toast_glb_ok')}${data.avatar.name} (${data.avatar.rig_profile})`);
    } catch (err) {
      setErr('av-glb-error', err.message);
    } finally {
      btn.disabled = false; btn.textContent = tr('btn_upload_glb');
    }
  });

  $('av-submit').addEventListener('click', async () => {
    setErr('av-error', '');
    if (!selectedPhoto) { setErr('av-error', tr('err_no_file')); return; }
    const name = $('av-name').value.trim() || selectedPhoto.name.replace(/\.[^.]+$/, '');
    const gender = $('av-gender').value || 'auto';
    const fitBody = $('av-opt-body').checked;
    const btn = $('av-submit');
    btn.disabled = true; btn.textContent = tr('btn_creating');
    try {
      const qs = new URLSearchParams({ filename: selectedPhoto.name, name, gender, fit_body: fitBody ? '1' : '0' });
      const resp = await fetch(`/api/avatars/from_photo?${qs.toString()}`, {
        method: 'POST',
        headers: { 'Content-Type': selectedPhoto.type || 'application/octet-stream' },
        body: selectedPhoto,
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok || !data.avatar) throw new Error(data.error || `HTTP ${resp.status}`);
      selectedPhoto = null; fi.value = ''; $('av-name').value = '';
      $('av-preview-row').classList.remove('show');
      await refreshAvatars();
      if (window.GNMStudio && window.GNMStudio.setAvatar) {
        await window.GNMStudio.setAvatar(data.avatar.id, data.avatar.name, { ...data.avatar, render_mode: 'gnm' });
      }
      closeModal();
      showToast(`${tr('toast_created')}${data.avatar.name} (${data.avatar.height_cm} cm)`);
    } catch (err) {
      setErr('av-error', err.message);
    } finally {
      btn.disabled = false; btn.textContent = tr('btn_create');
    }
  });

  window.GNMAvatarsUI = {
    openModal,
    syncLabels,
    refreshAvatars,
    resetToSource: () => { if (btnName) btnName.textContent = tr('btn_label'); },
  };
  syncLabels();
  refreshAvatars();
})();
