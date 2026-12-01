'use strict';

/* ---------- Mobile menu ---------- */
const menuButton = document.querySelector('.menu-button');
const menu = document.getElementById('menu');
menuButton.addEventListener('click', () => {
  const open = menu.classList.toggle('open');
  menuButton.setAttribute('aria-expanded', String(open));
});

/* ---------- Team picker ---------- */
const form = document.getElementById('match-form');
if (form) {
  const errorBox = document.getElementById('form-error');
  const submit = form.querySelector('[type="submit"]');
  const label = submit.querySelector('.submit-label');
  const chosen = (side) => form.querySelector(`input[name="${side}"]:checked`)?.value || '';
  const select = (side, team) => form.querySelectorAll(`input[name="${side}"]`)
    .forEach((input) => { input.checked = input.value === team; });

  function showError(message) {
    errorBox.querySelector('span').textContent = message;
    errorBox.hidden = !message;
  }

  // A team chosen on one side cannot be chosen on the other
  function refresh() {
    if (chosen('home') && chosen('home') === chosen('away')) select('away', '');
    for (const [side, other, placeholder] of [['home', 'away', 'Home team'], ['away', 'home', 'Away team']]) {
      form.querySelectorAll(`input[name="${side}"]`)
        .forEach((input) => { input.disabled = input.value === chosen(other); });
      form.querySelector(`[data-chosen="${side}"]`).textContent = chosen(side) || placeholder;
    }
  }

  form.addEventListener('change', () => { refresh(); showError(''); });

  document.getElementById('swap').addEventListener('click', () => {
    const [home, away] = [chosen('home'), chosen('away')];
    form.querySelectorAll('input').forEach((input) => { input.disabled = false; });
    select('home', away);
    select('away', home);
    refresh();
  });

  form.addEventListener('submit', (event) => {
    if (!chosen('home') || !chosen('away')) {
      event.preventDefault();
      showError('Choose a home team and an away team.');
      errorBox.scrollIntoView({ block: 'center' });
      return;
    }
    submit.disabled = true;
    label.textContent = 'Calculating...';
  });

  // Restore the button when the user comes back with the browser history
  window.addEventListener('pageshow', () => {
    submit.disabled = false;
    label.textContent = 'Predict Match';
    refresh();
  });
}

/* ---------- Analytics charts ---------- */
const source = document.getElementById('chart-data');
if (source && window.Chart) {
  const data = JSON.parse(source.textContent);
  const colors = { violet: '#9a5cf5', green: '#2fbf71', amber: '#e0a526', grid: '#2c3b7d', text: '#b5bddf' };
  Chart.defaults.color = colors.text;
  Chart.defaults.borderColor = colors.grid;
  Chart.defaults.font.family = 'Barlow, system-ui, sans-serif';
  Chart.defaults.font.size = 13;
  Chart.defaults.maintainAspectRatio = false;
  if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) Chart.defaults.animation = false;

  const percent = (v) => Math.round(v * 1000) / 10;
  const percentTooltip = { callbacks: { label: (c) => `${c.dataset.label}: ${c.raw ?? 'not applicable'}${c.raw === null ? '' : '%'}` } };
  const everyone = [...data.models, ...data.references];
  const shortName = (n) => n.replace('Reference: ', 'Rule: ');

  // Long names are written on several lines so that they are never cut
  const wrap = (text, width) => text.split(' ').reduce((lines, word) => {
    const last = lines[lines.length - 1];
    if (last && `${last} ${word}`.length > width) lines.push(word);
    else lines[lines.length - 1] = `${last} ${word}`.trim();
    return lines;
  }, ['']);
  const categoryTicks = (wide, narrow) => ({
    autoSkip: false,
    callback(value) { return wrap(this.getLabelForValue(value), this.chart.width < 600 ? narrow : wide); },
  });

  const bars = (id, labels, datasets) => new Chart(document.getElementById(id), {
    type: 'bar',
    data: { labels, datasets },
    options: { indexAxis: 'y', plugins: { tooltip: percentTooltip, legend: { position: 'bottom' } },
      scales: { x: { beginAtZero: true, ticks: { callback: (v) => `${v}%` } },
        y: { grid: { display: false }, ticks: categoryTicks(40, 18) } } },
  });
  const series = (label, color, values) => ({ label, backgroundColor: color, data: values, borderRadius: 3 });

  bars('accuracy-chart', everyone.map((m) => shortName(m.name)), [
    series('Validation', colors.violet, everyone.map((m) => (m.validation ? percent(m.validation.accuracy) : null))),
    series('Test', colors.green, everyone.map((m) => percent(m.test.accuracy))),
  ]);
  bars('prf-chart', everyone.map((m) => shortName(m.name)), [
    series('Precision', colors.violet, everyone.map((m) => percent(m.test.precision))),
    series('Recall', colors.green, everyone.map((m) => percent(m.test.recall))),
    series('F1-score', colors.amber, everyone.map((m) => percent(m.test.f1))),
  ]);

  new Chart(document.getElementById('importance-chart'), {
    type: 'bar',
    data: { labels: data.importance.map((i) => i.label),
      datasets: [series('Accuracy loss (points)', colors.violet, data.importance.map((i) => Math.round(i.value * 10000) / 100))] },
    options: { indexAxis: 'y', plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true }, y: { grid: { display: false }, ticks: categoryTicks(60, 20) } } },
  });

  const real = ['H', 'D', 'A'].map((c) => data.test_counts[c]);
  const predictedCounts = (m) => [0, 1, 2].map((j) => m.confusion.reduce((sum, row) => sum + row[j], 0));
  const selector = document.getElementById('model-select');
  const distribution = new Chart(document.getElementById('distribution-chart'), {
    type: 'bar',
    data: { labels: ['Home win', 'Draw', 'Away win'], datasets: [
      series('Real results', colors.green, real),
      series('Predicted', colors.violet, predictedCounts(data.models[selector.value])),
    ] },
    options: { plugins: { legend: { position: 'bottom' } },
      scales: { x: { grid: { display: false } }, y: { beginAtZero: true, title: { display: true, text: 'Matches' } } } },
  });

  function showModel() {
    const model = data.models[selector.value];
    const largest = Math.max(...model.confusion.flat());
    document.querySelectorAll('#matrix tbody tr').forEach((row, i) => {
      row.querySelectorAll('td').forEach((cell, j) => {
        cell.textContent = model.confusion[i][j];
        cell.style.setProperty('--heat', model.confusion[i][j] / largest);
      });
    });
    distribution.data.datasets[1].data = predictedCounts(model);
    distribution.update();
  }
  selector.addEventListener('change', showModel);
  showModel();
}
