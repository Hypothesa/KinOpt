// Record the kinopt-app video tutorial (docs/assets/video/kinopt-app.{webm,mp4}). Maintainer tool.
//
// Needs Node with Playwright and its Chromium, and ffmpeg. Usage, from the repository root:
//   pixi run kinopt example /tmp/kinopt-video-example
//   pixi run kinopt-app --workdir /tmp/kinopt-video-app --config /tmp/kinopt-video-example/config.toml --no-browser
//   PLAYWRIGHT=/path/to/node_modules/playwright LANG=en_US.UTF-8 \
//     node tools/record_app_video.cjs "<URL>" /tmp/kinopt-video-example /tmp/kinopt-video
//   ffmpeg -i /tmp/kinopt-video/*.webm -c:v libvpx-vp9 -crf 40 -b:v 0 -an docs/assets/video/kinopt-app.webm
//   ffmpeg -i /tmp/kinopt-video/*.webm -c:v libx264 -crf 28 -preset slow -pix_fmt yuv420p -movflags +faststart \
//     -an docs/assets/video/kinopt-app.mp4
// The captions are drawn by this script, not by the app; the working folder is shown as ~/kinopt-app.
const { chromium } = require(process.env.PLAYWRIGHT || 'playwright');
const [url, exampleDir, videoDir] = process.argv.slice(2);
const W = 1280, H = 720;
(async () => {
  const browser = await chromium.launch({ slowMo: 120, args: ['--lang=en-US'], env: { ...process.env, LANG: 'en_US.UTF-8', LANGUAGE: 'en_US', LC_ALL: 'en_US.UTF-8' } });
  const context = await browser.newContext({ viewport: { width: W, height: H }, locale: 'en-US',
    recordVideo: { dir: videoDir, size: { width: W, height: H } } });
  const page = await context.newPage();
  const wait = (ms) => page.waitForTimeout(ms);
  // Caption bar drawn by this recording script (not part of the app).
  const caption = async (text, ms = 3500) => {
    await page.evaluate((t) => {
      let el = document.getElementById('__caption');
      if (!el) {
        el = document.createElement('div'); el.id = '__caption';
        Object.assign(el.style, { position: 'fixed', left: '50%', bottom: '18px', transform: 'translateX(-50%)',
          maxWidth: '1000px', background: 'rgba(27,31,39,0.92)', color: '#fff', padding: '10px 18px',
          borderRadius: '8px', font: '500 17px system-ui, sans-serif', zIndex: 9999, textAlign: 'center',
          boxShadow: '0 6px 24px rgba(0,0,0,0.3)' });
        document.body.appendChild(el);
      }
      el.textContent = t;
      document.querySelector('#workdir').textContent = '~/kinopt-app';
    }, text);
    await wait(ms);
  };
  await page.goto(url);
  await page.waitForSelector('#basic select', { state: 'attached' });
  await caption('kinopt-app: a guided KinOpt run in the browser (local only; the link carries a session token)', 4500);
  await caption('Step 1 · Inputs: choose input1 (time series), its canonical ids and the network', 3500);
  await page.setInputFiles('input[data-role=input1]', `${exampleDir}/data/input1.csv`);
  await page.waitForFunction(() => document.querySelector('[data-status=input1]').textContent.includes('bytes'));
  await wait(1200);
  await page.setInputFiles('input[data-role=ids]', `${exampleDir}/data/ids.csv`);
  await page.setInputFiles('input[data-role=network]', ['manifest.json', 'nodes.parquet', 'edges.parquet']
    .map((f) => `${exampleDir}/data/network/${f}`));
  await page.selectOption('[name=time_unit]', 'min');
  await page.selectOption('[name=value_type]', 'linear_fc');
  await page.waitForFunction(() => !document.querySelector('#to-validation').disabled);
  await caption('The files are copied into the working folder; nothing is written outside it', 3500);
  await page.click('#to-validation');
  await page.waitForSelector('#checks table');
  await caption('Step 2 · Validation: coverage of the network and the checks of `kinopt validate`', 4500);
  await page.click('#to-configuration');
  await caption('Step 3 · Configuration: the settings of config.toml; the main ones first', 3500);
  await page.fill('#basic input[name=n_starts]', '4');
  await page.dispatchEvent('#basic input[name=n_starts]', 'change');
  await caption('Here: 4 multistart starts for a quick example run (the default is 64)', 3500);
  await page.click('details.advanced summary');
  await caption('Advanced options are folded away: seeds, jitter, scaling, time points (from config.toml), workers', 4000);
  await page.click('details.advanced summary');
  await page.click('#start');
  await caption('Step 4 · Run: progress per start, best objective so far and the live log; it can be cancelled', 3000);
  await page.waitForFunction(() => !document.querySelector('#to-results').disabled, null, { timeout: 300000 });
  await page.evaluate(() => { const l = document.querySelector('#log'); l.scrollTop = l.scrollHeight; });
  await caption('The run finished; its results and run bundle are in runs/<run id>/', 3500);
  await page.click('#to-results');
  await page.waitForSelector('#table table');
  await caption('Step 5 · Results: objective, SSE, R², convergence, constraint checks and KKT conditions', 4500);
  for (const [i, text] of [[2, 'Convergence of every start'], [4, 'Constraint checks: |Σα − 1|, |Σβ − 1| and the bounds'],
                           [5, 'α: the fitted kinase weight of every kinase–site edge'], [6, 'β: the weights of each kinase\'s components'],
                           [7, 'KKT conditions of the selected solution, with tolerances and verdicts']]) {
    await page.click(`#tabs button:nth-child(${i})`);
    await caption(text, 3000);
  }
  // Negative predictions: the caption states what this run shows (the count of flagged sites in the table).
  await page.click('#tabs button:nth-child(9)');
  const flagged = await page.evaluate(() => [...document.querySelectorAll('#table tbody tr')]
    .filter((tr) => tr.lastElementChild && tr.lastElementChild.textContent.trim() === 'yes').length);
  await caption(flagged === 0
    ? 'Negative predictions: checked per site; none in this run'
    : `Negative predictions: checked per site; ${flagged} site(s) flagged in this run`, 3500);
  await page.hover('#download');
  await caption('Download the run bundle (.kinopt.zip): every table, the workbook, inputs, configuration and log', 4500);
  await caption('The example data are random numbers: the fit itself means nothing here', 3000);
  await context.close();
  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
