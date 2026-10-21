const results = document.querySelector('#results');
const status = document.querySelector('#run-status');
const runButton = document.querySelector('#run-all');
const batchButton = document.querySelector('#run-batch');
const localButton = document.querySelector('#run-local');
const dialog = document.querySelector('#detail-dialog');
const speedTakeaway = document.querySelector('.speed-takeaway');
const initialResults = results.innerHTML;
const initialSpeedTakeaway = speedTakeaway.innerHTML;
let selectedDocument = document.querySelector('[name="document_id"]:checked').value;
let busy = false;

function setBusy(value) {
  busy = value;
  [runButton, batchButton, localButton, ...document.querySelectorAll('[name="document_id"]')].forEach(element => {
    element.disabled = value;
  });
}

function showDetails(title, template) {
  document.querySelector('#dialog-title').textContent = title;
  document.querySelector('#dialog-content').replaceChildren(template.content.cloneNode(true));
  dialog.showModal();
}

function updateComparison() {
  const local = document.querySelector('[data-method="nobodywho"]');
  const cloud = document.querySelector('[data-method="haiku"]');
  if (!local || !cloud) return;
  const localTime = Number(local.dataset.latency);
  const cloudTime = Number(cloud.dataset.latency);
  if (localTime <= 0 || cloudTime <= 0 || !Number.isFinite(cloudTime / localTime)) return;

  const ratio = cloudTime / localTime;
  const difference = Math.abs(cloudTime - localTime).toFixed(2);
  document.querySelector('#speed-comparison').textContent = ratio >= 1.05
    ? `${ratio.toFixed(1)}× faster.`
    : ratio <= 0.95 ? `${(1 / ratio).toFixed(1)}× slower.` : 'About the same.';
  const scope = results.dataset.scope === 'batch' ? 'this batch' : 'this invoice';
  document.querySelector('#speed-description').textContent = ratio >= 1.05
    ? `Local finished ${difference}s ahead in ${scope}.`
    : ratio <= 0.95 ? `Cloud finished ${difference}s ahead in ${scope}.` : `Similar extraction times in ${scope}.`;
}

async function runMethod(method, batch) {
  const panel = document.querySelector(`#panel-${method}`);
  const output = document.querySelector(`#output-${method}`);
  const timing = output.querySelector('.ready-value');
  const startedAt = performance.now();
  panel.dataset.state = 'loading';
  output.setAttribute('aria-busy', 'true');
  timing.className = 'loading-value';
  timing.textContent = '0.0s';
  output.querySelector('.timing-caption').textContent = batch ? 'Reading all invoices…' : 'Reading the invoice…';
  const timer = setInterval(() => {
    timing.textContent = `${((performance.now() - startedAt) / 1000).toFixed(1)}s`;
  }, 100);
  try {
    const response = await fetch(batch ? `/process-all/${method}` : `/process/${method}`, {
      method: 'POST',
      body: batch ? undefined : new URLSearchParams({ document_id: selectedDocument }),
      signal: AbortSignal.timeout(180000),
    });
    if (!response.ok) throw new Error('request failed');
    output.innerHTML = await response.text();
    panel.dataset.state = output.querySelector('.method-error') ? 'error' : 'complete';
  } catch {
    output.innerHTML = '<div class="method-error" role="alert"><span class="metric-label">Connection interrupted</span><strong>Couldn\'t finish.</strong><p>Check that the demo server is running, then try again.</p></div>';
    panel.dataset.state = 'error';
  } finally {
    clearInterval(timer);
    output.setAttribute('aria-busy', 'false');
    updateComparison();
  }
}

async function runComparison(methods, batch = false) {
  if (busy) return;
  setBusy(true);
  results.innerHTML = initialResults;
  results.dataset.scope = batch ? 'batch' : 'invoice';
  speedTakeaway.innerHTML = initialSpeedTakeaway;
  const activeButton = batch ? batchButton : methods.length === 1 ? localButton : runButton;
  const originalLabel = activeButton.textContent;
  if (activeButton === runButton) activeButton.querySelector('span:last-child').textContent = 'Reading invoice…';
  else activeButton.textContent = batch ? 'Reading all invoices…' : 'Reading invoice…';
  status.textContent = batch
    ? 'Reading every invoice on this computer and in the cloud.'
    : methods.length === 2 ? 'Reading the same invoice on this computer and in the cloud.' : 'Reading on this computer. Nothing is sent to a cloud AI service.';
  try {
    await Promise.all(methods.map(method => runMethod(method, batch)));
    const failed = results.querySelector('[data-state="error"], .batch-error');
    status.textContent = failed ? 'One or more extractions failed. You can run it again.' : batch ? 'All invoices are complete. Open an invoice to review its extracted fields.' : 'Real results from this run. Compare the extracted fields with the original invoice.';
  } finally {
    setBusy(false);
    if (activeButton === runButton) activeButton.querySelector('span:last-child').textContent = 'Run comparison';
    else activeButton.textContent = originalLabel;
  }
}

runButton.addEventListener('click', () => runComparison(['nobodywho', 'haiku']));
batchButton.addEventListener('click', () => runComparison(['nobodywho', 'haiku'], true));
localButton.addEventListener('click', () => runComparison(['nobodywho']));

document.addEventListener('change', async event => {
  if (!event.target.matches('[name="document_id"]') || busy) return;
  const nextDocument = event.target.value;
  setBusy(true);
  status.textContent = 'Loading invoice…';
  try {
    const response = await fetch(`/preview/${nextDocument}`, { signal: AbortSignal.timeout(15000) });
    if (!response.ok) throw new Error('request failed');
    const page = new DOMParser().parseFromString(await response.text(), 'text/html');
    document.querySelector('#document-preview').replaceWith(page.querySelector('#document-preview'));
    results.innerHTML = page.querySelector('#fresh-results').innerHTML;
    results.dataset.scope = 'invoice';
    speedTakeaway.innerHTML = initialSpeedTakeaway;
    selectedDocument = nextDocument;
    status.textContent = 'New invoice selected. Ready to compare.';
  } catch {
    document.querySelector(`[name="document_id"][value="${selectedDocument}"]`).checked = true;
    status.textContent = 'Could not load that invoice. Your previous selection is unchanged.';
  } finally {
    setBusy(false);
  }
});

document.addEventListener('click', event => {
  const button = event.target.closest('button');
  if (!button) return;
  if (button.hasAttribute('data-show-expected')) showDetails('Original invoice data', document.querySelector('#expected-data'));
});
document.querySelector('#close-dialog').addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => {
  const bounds = dialog.getBoundingClientRect();
  if (event.target === dialog && (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom)) dialog.close();
});
const fullscreenButton = document.querySelector('#fullscreen');
if (!document.fullscreenEnabled) fullscreenButton.hidden = true;
fullscreenButton.addEventListener('click', async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await document.documentElement.requestFullscreen();
  } catch {
    status.textContent = 'Fullscreen is unavailable in this browser.';
  }
});
document.addEventListener('fullscreenchange', () => {
  fullscreenButton.setAttribute('aria-label', document.fullscreenElement ? 'Exit fullscreen' : 'Enter fullscreen');
});
