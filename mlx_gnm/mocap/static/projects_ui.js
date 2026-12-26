/* Multi-Project Manager & Video Import Workflow UI for Pure-MLX GNM Body Studio */
(function () {
  const STAGES = [
    { key: 'normalize', zh: '1. 视频标准', en: '1. Normalize' },
    { key: 'stage1', zh: '2. 3D 人体', en: '2. SAM 3D' },
    { key: 'fit_body', zh: '3. GNM 拟合', en: '3. GNM Fit' },
    { key: 'face_fusion', zh: '4. 面部融合', en: '4. GNM Face' },
    { key: 'foot_lock', zh: '5. 脚底锁地', en: '5. Foot Lock' },
  ];
  const STAGE_ORDER = ['queued', 'normalize', 'stage1', 'fit_body', 'face_fusion', 'foot_lock', 'done'];

  const L = {
    zh: {
      btn_import: '+ 导入视频',
      proj_modal_title: '项目管理与切换',
      proj_modal_sub: '切换任意视频项目（< 50 ms 热加载），或导入新视频创建独立 3D 动捕项目',
      imp_modal_title: '导入视频创建新项目',
      imp_modal_sub: '全自动流水线：SAM 3D Body 网格重建 → 纯 MLX GNM Body 5 层拟合 → GNM 面部融合 → 脚底锁地',
      tab_upload: '上传视频文件',
      tab_local: '本机文件路径',
      dz_title: '拖拽视频到此处，或点击选择文件',
      dz_hint: '支持 MP4 / MOV / MKV / WebM（自动标准化帧率与原声，单文件上限 1.5 GB）',
      lbl_local_path: '本机视频绝对路径（零拷贝直读）',
      lbl_name: '项目名称',
      lbl_fps: '目标帧率',
      lbl_maxsec: '截取时长上限',
      lbl_start: '起始偏移 (秒)',
      lbl_quality: '拟合精度档位',
      opt_full: '完整视频',
      opt_5s: '前 5 秒（极速试跑）',
      opt_10s: '前 10 秒',
      opt_15s: '前 15 秒',
      opt_30s: '前 30 秒',
      opt_std: '标准精修 (推荐)',
      opt_fast: '快速预览 (2× 提速)',
      chk_face: 'GNM 面部融合',
      chk_foot: '脚底锁地',
      chk_hand: '旧版 Stage1 手部重扫 (慢 10×)',
      btn_start: '🚀 开始 3D 动捕与建模',
      btn_bg: '后台运行（继续看当前模型）',
      btn_cancel: '取消任务',
      btn_close: '关闭',
      btn_new_from_list: '+ 导入新视频创建项目',
      badge_active: '当前使用',
      btn_switch: '切换加载',
      btn_rename: '重命名',
      btn_delete: '删除',
      btn_del_confirm: '确认删除?',
      tag_default: '默认示例',
      tag_face: 'GNM 面部',
      tag_foot: '脚底锁地',
      toast_switched: '已切换至项目：',
      toast_created: '新项目创建完成并已自动加载：',
      toast_deleted: '已删除项目',
      toast_cancelled: '已取消导入任务',
      err_no_file: '请先选择一个视频文件。',
      err_no_path: '请输入有效的本机视频绝对路径。',
    },
    en: {
      btn_import: '+ Import Video',
      proj_modal_title: 'Projects & Switcher',
      proj_modal_sub: 'Hot-swap between 3D mocap projects (< 50 ms) or import a new RGB video',
      imp_modal_title: 'Import Video → New 3D Project',
      imp_modal_sub: 'Automated Pure-MLX pipeline: SAM 3D Body → GNM Body 5-Layer Fit → GNM Face → Foot Lock',
      tab_upload: 'Upload Video File',
      tab_local: 'Local File Path',
      dz_title: 'Drop video here or click to browse',
      dz_hint: 'MP4 / MOV / MKV / WebM (auto CFR + AAC audio sync, up to 1.5 GB)',
      lbl_local_path: 'Local absolute video path (zero-copy)',
      lbl_name: 'Project Name',
      lbl_fps: 'Target FPS',
      lbl_maxsec: 'Max Clip Length',
      lbl_start: 'Start Offset (s)',
      lbl_quality: 'Fitting Quality',
      opt_full: 'Full Video',
      opt_5s: 'First 5s (Fast Test)',
      opt_10s: 'First 10s',
      opt_15s: 'First 15s',
      opt_30s: 'First 30s',
      opt_std: 'Standard (Recommended)',
      opt_fast: 'Fast Preview (2×)',
      chk_face: 'GNM Face Fusion',
      chk_foot: 'Foot Lock',
      chk_hand: 'Legacy Stage1 Hand (10× slower)',
      btn_start: '🚀 Start 3D Mocap Build',
      btn_bg: 'Run in Background',
      btn_cancel: 'Cancel Job',
      btn_close: 'Close',
      btn_new_from_list: '+ Import New Video Project',
      badge_active: 'Active',
      btn_switch: 'Load Project',
      btn_rename: 'Rename',
      btn_delete: 'Delete',
      btn_del_confirm: 'Confirm?',
      tag_default: 'Built-in',
      tag_face: 'GNM Face',
      tag_foot: 'Foot Lock',
      toast_switched: 'Switched project: ',
      toast_created: 'New project ready & loaded: ',
      toast_deleted: 'Project deleted',
      toast_cancelled: 'Import job cancelled',
      err_no_file: 'Please select a video file first.',
      err_no_path: 'Please enter an absolute local video path.',
    },
  };

  function curLang() {
    return (window.GNMStudio && window.GNMStudio.getLang) ? window.GNMStudio.getLang() : 'zh';
  }
  function tr(k) {
    const l = curLang();
    return (L[l] && L[l][k]) || L.zh[k] || k;
  }

  let projectsState = { active_project_id: 'default', active_project_name: '', projects: [], jobs: [] };
  let activeJobId = null;
  let pollTimer = null;
  let selectedFile = null;
  let previewObjUrl = null;
  let importMode = 'upload'; // 'upload' | 'local'
  let pendingDeleteId = null;

  // ---------- Toast ----------
  const toastEl = document.createElement('div');
  toastEl.className = 'gnm-toast';
  document.body.appendChild(toastEl);
  let toastTimer = null;
  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.remove('show'), 3600);
  }

  // ---------- Inject Modals DOM ----------
  const modalRoot = document.createElement('div');
  modalRoot.innerHTML = `
    <!-- Project Switcher Modal -->
    <div class="gnm-modal-backdrop" id="proj-modal-backdrop">
      <div class="gnm-modal wide">
        <div class="gnm-modal-head">
          <div>
            <div class="gnm-modal-title" id="pm-title"></div>
            <div class="gnm-modal-sub" id="pm-sub"></div>
          </div>
          <button class="mini-btn" id="pm-close">✕</button>
        </div>
        <div class="gnm-modal-body">
          <div class="proj-list" id="proj-list"></div>
        </div>
        <div class="gnm-modal-foot">
          <span id="pm-count" style="font-size:11.5px;color:var(--muted);"></span>
          <div style="display:flex;gap:8px;">
            <button class="import-cta-btn" id="pm-open-import"></button>
            <button class="mini-btn" id="pm-close-foot"></button>
          </div>
        </div>
      </div>
    </div>

    <!-- Import Video Modal -->
    <div class="gnm-modal-backdrop" id="imp-modal-backdrop">
      <div class="gnm-modal">
        <div class="gnm-modal-head">
          <div>
            <div class="gnm-modal-title" id="im-title"></div>
            <div class="gnm-modal-sub" id="im-sub"></div>
          </div>
          <button class="mini-btn" id="im-close">✕</button>
        </div>
        <div class="gnm-modal-body">
          <div id="imp-form-view" style="display:flex;flex-direction:column;gap:12px;">
            <div class="imp-mode-tabs">
              <button class="imp-mode-btn active" id="imp-tab-upload" data-mode="upload"></button>
              <button class="imp-mode-btn" id="imp-tab-local" data-mode="local"></button>
            </div>

            <div id="imp-upload-pane" style="display:flex;flex-direction:column;gap:10px;">
              <div class="dropzone" id="imp-dropzone">
                <input type="file" id="imp-file-input" accept="video/*,.mp4,.mov,.mkv,.webm,.m4v" />
                <div class="dz-icon">🎬</div>
                <div class="dz-title" id="im-dz-title"></div>
                <div class="dz-hint" id="im-dz-hint"></div>
              </div>
              <div class="vid-preview-row" id="imp-preview-row">
                <video id="imp-preview-vid" muted playsinline preload="metadata"></video>
                <div class="vid-preview-meta">
                  <div class="vid-preview-name" id="imp-preview-name"></div>
                  <div class="vid-preview-sub" id="imp-preview-sub"></div>
                </div>
                <button class="mini-btn" id="imp-clear-file">✕</button>
              </div>
            </div>

            <div id="imp-local-pane" style="display:none;">
              <div class="imp-field">
                <label id="im-lbl-local"></label>
                <input class="imp-input" id="imp-local-path" type="text" placeholder="/path/to/dance.mp4" />
              </div>
            </div>

            <div class="imp-field">
              <label id="im-lbl-name"></label>
              <input class="imp-input" id="imp-name" type="text" maxlength="64" placeholder="例如：街舞测试 01" />
            </div>

            <div class="imp-grid-3">
              <div class="imp-field">
                <label id="im-lbl-fps"></label>
                <select class="imp-select" id="imp-fps">
                  <option value="30" selected>30 fps</option>
                  <option value="24">24 fps</option>
                  <option value="15">15 fps</option>
                </select>
              </div>
              <div class="imp-field">
                <label id="im-lbl-maxsec"></label>
                <select class="imp-select" id="imp-maxsec">
                  <option value="0" id="im-opt-full"></option>
                  <option value="5" id="im-opt-5s"></option>
                  <option value="10" id="im-opt-10s"></option>
                  <option value="15" id="im-opt-15s"></option>
                  <option value="30" id="im-opt-30s"></option>
                </select>
              </div>
              <div class="imp-field">
                <label id="im-lbl-start"></label>
                <input class="imp-input" id="imp-start" type="number" min="0" step="0.5" value="0" />
              </div>
            </div>

            <div class="imp-field">
              <label id="im-lbl-quality"></label>
              <select class="imp-select" id="imp-quality">
                <option value="standard" id="im-opt-std"></option>
                <option value="fast" id="im-opt-fast"></option>
              </select>
            </div>

            <div class="imp-checks">
              <label class="imp-check"><span id="im-chk-face"></span><input type="checkbox" id="imp-opt-face" checked /></label>
              <label class="imp-check"><span id="im-chk-foot"></span><input type="checkbox" id="imp-opt-foot" checked /></label>
              <label class="imp-check" title="V2.2 已默认开启 42 关节高清 Apple Vision 手部追踪；仅调试对比时才需勾选旧版 Stage1 重扫"><span id="im-chk-hand"></span><input type="checkbox" id="imp-opt-hand" /></label>
            </div>

            <div class="imp-error-box" id="imp-error"></div>
          </div>

          <!-- Running Pipeline Progress View -->
          <div id="imp-progress-view" style="display:none;flex-direction:column;gap:12px;">
            <div class="pipe-stepper" id="pipe-stepper"></div>
            <div class="prog-meta-row">
              <span id="prog-msg">准备中...</span>
              <span id="prog-pct" style="font-family:ui-monospace,monospace;">0%</span>
            </div>
            <div class="prog-bar-wrap"><div class="prog-bar-fill" id="prog-bar-fill"></div></div>
            <div style="display:flex;justify-content:space-between;font-size:11px;color:var(--muted);">
              <span id="prog-proj-name"></span>
              <span id="prog-elapsed">0.0s</span>
            </div>
            <div class="prog-logs" id="prog-logs"></div>
            <div class="imp-error-box" id="prog-error"></div>
          </div>
        </div>
        <div class="gnm-modal-foot" id="imp-foot-form">
          <span style="font-size:11px;color:var(--muted);" id="im-foot-hint">Apple Silicon Pure-MLX</span>
          <div style="display:flex;gap:8px;">
            <button class="mini-btn" id="im-cancel-form"></button>
            <button class="import-cta-btn" id="im-submit"></button>
          </div>
        </div>
        <div class="gnm-modal-foot" id="imp-foot-prog" style="display:none;">
          <button class="mini-btn" id="im-cancel-job" style="color:#ef4444;border-color:rgba(239,68,68,0.35);"></button>
          <button class="mini-btn" id="im-bg-job"></button>
        </div>
      </div>
    </div>
  `;
  document.body.appendChild(modalRoot);

  const $ = (id) => document.getElementById(id);
  const btnProjects = $('btn-projects');
  const btnProjName = $('btn-projects-name');
  const btnImport = $('btn-import-video');
  const btnJobPill = $('btn-job-pill');
  const btnJobPillText = $('btn-job-pill-text');

  function syncLabels() {
    if (btnImport) btnImport.textContent = tr('btn_import');
    $('pm-title').textContent = tr('proj_modal_title');
    $('pm-sub').textContent = tr('proj_modal_sub');
    $('pm-open-import').textContent = tr('btn_new_from_list');
    $('pm-close-foot').textContent = tr('btn_close');

    $('im-title').textContent = tr('imp_modal_title');
    $('im-sub').textContent = tr('imp_modal_sub');
    $('imp-tab-upload').textContent = tr('tab_upload');
    $('imp-tab-local').textContent = tr('tab_local');
    $('im-dz-title').textContent = tr('dz_title');
    $('im-dz-hint').textContent = tr('dz_hint');
    $('im-lbl-local').textContent = tr('lbl_local_path');
    $('im-lbl-name').textContent = tr('lbl_name');
    $('im-lbl-fps').textContent = tr('lbl_fps');
    $('im-lbl-maxsec').textContent = tr('lbl_maxsec');
    $('im-lbl-start').textContent = tr('lbl_start');
    $('im-lbl-quality').textContent = tr('lbl_quality');
    $('im-opt-full').textContent = tr('opt_full');
    $('im-opt-5s').textContent = tr('opt_5s');
    $('im-opt-10s').textContent = tr('opt_10s');
    $('im-opt-15s').textContent = tr('opt_15s');
    $('im-opt-30s').textContent = tr('opt_30s');
    $('im-opt-std').textContent = tr('opt_std');
    $('im-opt-fast').textContent = tr('opt_fast');
    $('im-chk-face').textContent = tr('chk_face');
    $('im-chk-foot').textContent = tr('chk_foot');
    $('im-chk-hand').textContent = tr('chk_hand');
    $('im-submit').textContent = tr('btn_start');
    $('im-cancel-form').textContent = tr('btn_close');
    $('im-cancel-job').textContent = tr('btn_cancel');
    $('im-bg-job').textContent = tr('btn_bg');
    renderStepper('queued');
    renderProjectsList();
  }

  function renderStepper(curStage) {
    const idx = STAGE_ORDER.indexOf(curStage);
    const l = curLang();
    $('pipe-stepper').innerHTML = STAGES.map((st, i) => {
      const stIdx = STAGE_ORDER.indexOf(st.key);
      let cls = 'pipe-step';
      if (idx > stIdx || curStage === 'done') cls += ' done';
      else if (idx === stIdx) cls += ' active';
      return `<div class="${cls}">${l === 'en' ? st.en : st.zh}</div>`;
    }).join('');
  }

  // ---------- Projects API & Switcher ----------
  async function refreshProjects() {
    const resp = await fetch('/api/projects');
    if (!resp.ok) return;
    projectsState = await resp.json();
    if (btnProjName) btnProjName.textContent = projectsState.active_project_name || projectsState.active_project_id;
    renderProjectsList();
    // Auto-resume polling if a job is currently running on the server
    const running = (projectsState.jobs || []).find(j => j.status === 'queued' || j.status === 'running');
    if (running && !activeJobId) {
      activeJobId = running.id;
      updateJobUI(running);
      startPolling(running.id);
    }
  }

  function renderProjectsList() {
    const wrap = $('proj-list');
    if (!wrap) return;
    const list = projectsState.projects || [];
    const activeId = projectsState.active_project_id;
    $('pm-count').textContent = curLang() === 'en' ? `${list.length} project(s)` : `共 ${list.length} 个项目`;

    wrap.innerHTML = list.map((p) => {
      const isActive = p.id === activeId;
      const thumbHtml = p.has_thumb
        ? `<img src="/api/projects/${encodeURIComponent(p.id)}/thumb?t=${encodeURIComponent(p.created_at || '')}" alt="" />`
        : `<div class="proj-thumb-fallback">🕺</div>`;
      const tags = [];
      if (p.builtin) tags.push(`<span class="proj-tag">${tr('tag_default')}</span>`);
      if (p.has_face_fusion) tags.push(`<span class="proj-tag">${tr('tag_face')}</span>`);
      if (p.has_foot_lock) tags.push(`<span class="proj-tag">${tr('tag_foot')}</span>`);
      const delLabel = pendingDeleteId === p.id ? tr('btn_del_confirm') : '🗑';
      return `
        <div class="proj-card ${isActive ? 'active' : ''}" data-pid="${p.id}">
          <div class="proj-thumb-box" data-act="switch" data-pid="${p.id}">
            ${thumbHtml}
            ${isActive ? `<span class="proj-active-tag">${tr('badge_active')}</span>` : ''}
          </div>
          <div class="proj-card-body">
            <div class="proj-card-name" title="${escapeHtml(p.name)}">${escapeHtml(p.name)}</div>
            <div class="proj-card-meta">${p.num_frames}f · ${p.fps} fps · ${p.duration_s}s</div>
            <div class="proj-card-tags">${tags.join('')}</div>
            <div class="proj-card-actions">
              <button class="${isActive ? 'mini-btn active' : 'mini-btn'}" data-act="switch" data-pid="${p.id}">
                ${isActive ? tr('badge_active') : tr('btn_switch')}
              </button>
              ${p.builtin ? '' : `<button class="mini-btn proj-del-btn" data-act="delete" data-pid="${p.id}" title="${tr('btn_delete')}">${delLabel}</button>`}
            </div>
          </div>
        </div>
      `;
    }).join('');
  }

  function escapeHtml(s) {
    return String(s || '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }

  async function activateProject(pid, silentToast = false) {
    const resp = await fetch(`/api/projects/${encodeURIComponent(pid)}/activate`, { method: 'POST' });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      showToast(err.error || '切换失败');
      return;
    }
    const data = await resp.json();
    if (window.GNMStudio && window.GNMStudio.reloadActiveProject) {
      await window.GNMStudio.reloadActiveProject(pid);
    }
    await refreshProjects();
    closeProjModal();
    if (!silentToast) showToast(`${tr('toast_switched')}${data.project?.name || pid}`);
  }

  $('proj-list').addEventListener('click', async (ev) => {
    const btn = ev.target.closest('[data-act]');
    if (!btn) return;
    const act = btn.dataset.act;
    const pid = btn.dataset.pid;
    if (act === 'switch') {
      await activateProject(pid);
    } else if (act === 'delete') {
      if (pendingDeleteId !== pid) {
        pendingDeleteId = pid;
        renderProjectsList();
        return;
      }
      pendingDeleteId = null;
      const resp = await fetch(`/api/projects/${encodeURIComponent(pid)}`, { method: 'DELETE' });
      if (resp.ok) {
        const res = await resp.json();
        if (res.switched_to && window.GNMStudio && window.GNMStudio.reloadActiveProject) {
          await window.GNMStudio.reloadActiveProject(res.switched_to.project_id);
        }
        await refreshProjects();
        showToast(tr('toast_deleted'));
      }
    }
  });

  // ---------- Modal open/close ----------
  function openProjModal() {
    pendingDeleteId = null;
    refreshProjects();
    $('proj-modal-backdrop').classList.add('open');
  }
  function closeProjModal() {
    $('proj-modal-backdrop').classList.remove('open');
  }
  function openImportModal() {
    closeProjModal();
    if (activeJobId) {
      showProgressView(true);
    } else {
      showProgressView(false);
    }
    $('imp-modal-backdrop').classList.add('open');
  }
  function closeImportModal() {
    $('imp-modal-backdrop').classList.remove('open');
  }

  function showProgressView(inProg) {
    $('imp-form-view').style.display = inProg ? 'none' : 'flex';
    $('imp-foot-form').style.display = inProg ? 'none' : 'flex';
    $('imp-progress-view').style.display = inProg ? 'flex' : 'none';
    $('imp-foot-prog').style.display = inProg ? 'flex' : 'none';
  }

  if (btnProjects) btnProjects.addEventListener('click', openProjModal);
  if (btnImport) btnImport.addEventListener('click', openImportModal);
  if (btnJobPill) btnJobPill.addEventListener('click', openImportModal);
  $('pm-close').addEventListener('click', closeProjModal);
  $('pm-close-foot').addEventListener('click', closeProjModal);
  $('pm-open-import').addEventListener('click', openImportModal);
  $('im-close').addEventListener('click', closeImportModal);
  $('im-cancel-form').addEventListener('click', closeImportModal);
  $('im-bg-job').addEventListener('click', closeImportModal);
  $('proj-modal-backdrop').addEventListener('click', (e) => { if (e.target === e.currentTarget) closeProjModal(); });
  $('imp-modal-backdrop').addEventListener('click', (e) => { if (e.target === e.currentTarget) closeImportModal(); });

  // ---------- Import Form Interactions ----------
  document.querySelectorAll('.imp-mode-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      importMode = btn.dataset.mode;
      document.querySelectorAll('.imp-mode-btn').forEach(b => b.classList.toggle('active', b === btn));
      $('imp-upload-pane').style.display = importMode === 'upload' ? 'flex' : 'none';
      $('imp-local-pane').style.display = importMode === 'local' ? 'block' : 'none';
      setFormError('');
    });
  });

  function setFormError(msg) {
    const el = $('imp-error');
    el.textContent = msg || '';
    el.classList.toggle('show', Boolean(msg));
  }

  function handleSelectedFile(file) {
    if (!file) return;
    selectedFile = file;
    setFormError('');
    if (previewObjUrl) URL.revokeObjectURL(previewObjUrl);
    previewObjUrl = URL.createObjectURL(file);
    const pv = $('imp-preview-vid');
    pv.src = previewObjUrl;
    $('imp-preview-name').textContent = file.name;
    const mb = (file.size / (1024 * 1024)).toFixed(2);
    $('imp-preview-sub').textContent = `${mb} MB`;
    pv.onloadedmetadata = () => {
      $('imp-preview-sub').textContent = `${mb} MB · ${pv.videoWidth}×${pv.videoHeight} · ${pv.duration.toFixed(1)}s`;
    };
    $('imp-preview-row').classList.add('show');
    if (!$('imp-name').value.trim()) {
      $('imp-name').value = file.name.replace(/\.[^.]+$/, '').slice(0, 48);
    }
  }

  const dz = $('imp-dropzone');
  const fileInput = $('imp-file-input');
  fileInput.addEventListener('change', () => {
    if (fileInput.files && fileInput.files[0]) handleSelectedFile(fileInput.files[0]);
  });
  dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('dragover'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('dragover'));
  dz.addEventListener('drop', (e) => {
    e.preventDefault();
    dz.classList.remove('dragover');
    if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleSelectedFile(e.dataTransfer.files[0]);
    }
  });
  $('imp-clear-file').addEventListener('click', () => {
    selectedFile = null;
    fileInput.value = '';
    $('imp-preview-row').classList.remove('show');
    $('imp-preview-vid').removeAttribute('src');
  });

  // ---------- Submit Import & Live Polling ----------
  $('im-submit').addEventListener('click', async () => {
    setFormError('');
    const name = $('imp-name').value.trim();
    const fps = parseFloat($('imp-fps').value) || 30;
    const maxSec = parseFloat($('imp-maxsec').value) || 0;
    const startSec = Math.max(0, parseFloat($('imp-start').value) || 0);
    const quality = $('imp-quality').value || 'standard';
    const fuseFace = $('imp-opt-face').checked;
    const footLock = $('imp-opt-foot').checked;
    const handRefine = $('imp-opt-hand').checked;

    if (importMode === 'local') {
      const localPath = $('imp-local-path').value.trim();
      if (!localPath) { setFormError(tr('err_no_path')); return; }
      $('im-submit').disabled = true;
      try {
        const resp = await fetch('/api/projects/import', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            video_path: localPath,
            name: name || undefined,
            fps, start_sec: startSec, max_seconds: maxSec,
            fuse_face: fuseFace, foot_lock: footLock, hand_refine: handRefine, quality,
          }),
        });
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
        onJobAccepted(data.job);
      } catch (err) {
        setFormError(err.message);
      } finally {
        $('im-submit').disabled = false;
      }
      return;
    }

    if (!selectedFile) { setFormError(tr('err_no_file')); return; }
    showProgressView(true);
    $('prog-error').classList.remove('show');
    $('prog-proj-name').textContent = name || selectedFile.name;
    $('prog-msg').textContent = curLang() === 'en' ? 'Uploading video...' : '正在上传视频到本机服务端...';
    $('prog-pct').textContent = '0%';
    $('prog-bar-fill').style.width = '0%';
    $('prog-logs').textContent = `> 上传 ${selectedFile.name} (${(selectedFile.size / (1024 * 1024)).toFixed(2)} MB)...`;
    renderStepper('queued');

    const params = new URLSearchParams({
      filename: selectedFile.name,
      name: name || selectedFile.name.replace(/\.[^.]+$/, ''),
      fps: String(fps),
      start_sec: String(startSec),
      max_seconds: String(maxSec),
      fuse_face: fuseFace ? '1' : '0',
      foot_lock: footLock ? '1' : '0',
      hand_refine: handRefine ? '1' : '0',
      quality,
    });

    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/projects/import?${params.toString()}`);
    xhr.setRequestHeader('Content-Type', selectedFile.type || 'application/octet-stream');
    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable) {
        const pct = Math.round((ev.loaded / ev.total) * 100);
        $('prog-pct').textContent = `${pct}%`;
        $('prog-bar-fill').style.width = `${Math.max(2, pct * 0.08)}%`;
      }
    };
    xhr.onload = () => {
      try {
        const data = JSON.parse(xhr.responseText || '{}');
        if (xhr.status >= 200 && xhr.status < 300 && data.job) {
          onJobAccepted(data.job);
        } else {
          showProgressView(false);
          setFormError(data.error || `上传失败 (HTTP ${xhr.status})`);
        }
      } catch (e) {
        showProgressView(false);
        setFormError(`响应解析失败: ${e.message}`);
      }
    };
    xhr.onerror = () => {
      showProgressView(false);
      setFormError('网络错误：无法连接到本机服务端。');
    };
    xhr.send(selectedFile);
  });

  function onJobAccepted(job) {
    activeJobId = job.id;
    showProgressView(true);
    updateJobUI(job);
    startPolling(job.id);
  }

  function updateJobUI(job) {
    const pct = Math.round(job.progress || 0);
    renderStepper(job.stage || 'queued');
    $('prog-msg').textContent = job.message || '';
    $('prog-pct').textContent = `${pct}%`;
    $('prog-bar-fill').style.width = `${pct}%`;
    $('prog-proj-name').textContent = job.name || job.project_id;
    $('prog-elapsed').textContent = `${(job.elapsed_s || 0).toFixed(1)}s`;
    const logs = job.logs || [];
    const logsEl = $('prog-logs');
    logsEl.innerHTML = logs.map(l => `<div>• ${escapeHtml(l)}</div>`).join('');
    logsEl.scrollTop = logsEl.scrollHeight;

    const running = job.status === 'queued' || job.status === 'running';
    if (btnJobPill) {
      btnJobPill.classList.toggle('visible', running);
      if (btnJobPillText) btnJobPillText.textContent = `${pct}% · ${job.name}`;
    }
    const errEl = $('prog-error');
    if (job.status === 'failed') {
      errEl.textContent = job.error || job.message || '构建失败';
      errEl.classList.add('show');
    } else {
      errEl.classList.remove('show');
    }
  }

  function startPolling(jobId) {
    clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      try {
        const resp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`);
        if (!resp.ok) return;
        const job = await resp.json();
        updateJobUI(job);
        if (job.status === 'completed') {
          clearInterval(pollTimer);
          activeJobId = null;
          if (btnJobPill) btnJobPill.classList.remove('visible');
          selectedFile = null;
          fileInput.value = '';
          $('imp-name').value = '';
          $('imp-preview-row').classList.remove('show');
          await activateProject(job.project_id, true);
          closeImportModal();
          showProgressView(false);
          showToast(`${tr('toast_created')}${job.name}`);
        } else if (job.status === 'failed' || job.status === 'cancelled') {
          clearInterval(pollTimer);
          activeJobId = null;
          if (btnJobPill) btnJobPill.classList.remove('visible');
          $('im-bg-job').textContent = tr('btn_close');
        }
      } catch (_) {}
    }, 900);
  }

  $('im-cancel-job').addEventListener('click', async () => {
    if (!activeJobId) { closeImportModal(); showProgressView(false); return; }
    const jid = activeJobId;
    await fetch(`/api/jobs/${encodeURIComponent(jid)}/cancel`, { method: 'POST' });
    clearInterval(pollTimer);
    activeJobId = null;
    if (btnJobPill) btnJobPill.classList.remove('visible');
    closeImportModal();
    showProgressView(false);
    showToast(tr('toast_cancelled'));
  });

  // Expose refresh hooks for language switches & studio boot
  window.GNMProjectsUI = {
    syncLabels,
    refreshProjects,
    openImportModal,
    openProjModal,
  };
  syncLabels();
  refreshProjects();
})();
