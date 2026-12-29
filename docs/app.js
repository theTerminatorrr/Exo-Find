const colors = {
    Transit: '#79dce8',
    'Radial Velocity': '#8498ad',
    Microlensing: '#50d7ca',
    Imaging: '#aab8c8',
    'Pulsar Timing': '#d77ebc',
    Other: '#c1e88e',
};
const types = [
    ['Terrestrial', '#d65cb5'],
    ['Super Earth', '#9d75ef'],
    ['Neptune-like', '#70dce7'],
    ['Gas Giant', '#e8b36d'],
    ['Unknown', '#8498ad'],
];
const $ = (id) => document.getElementById(id);
let planets = [],
    selected = null;
const method = (p) => (p.discoverymethod in colors ? p.discoverymethod : 'Other');
const type = (p) => {
    const r = p.pl_rade;
    return r == null
        ? 'Unknown'
        : r < 1.25
            ? 'Terrestrial'
            : r < 2
                ? 'Super Earth'
                : r < 6
                    ? 'Neptune-like'
                    : 'Gas Giant';
};
const count = (list, f, k) => list.filter((p) => f(p) === k).length;
function show(p) {
    const box = $('planetInfo');
    box.textContent = '';
    const rows = p
        ? [
            ['Planet name', p.pl_name],
            ['Discovery year', p.disc_year],
            ['Planet type', type(p)],
            ['Detection method', p.discoverymethod],
        ]
        : [['Result', 'No planet with that name']];
    for (const [k, v] of rows) {
        const d = document.createElement('div');
        d.className = 'info-row';
        d.append(
            Object.assign(document.createElement('span'), { className: 'subtle', textContent: k }),
            Object.assign(document.createElement('strong'), { textContent: v ?? 'Unknown' }),
        );
        box.append(d);
    }
}
function search() {
    const q = $('planetSearch').value.trim().toLowerCase();
    if (q) show(planets.find((p) => p.pl_name.toLowerCase() === q));
}
function render() {
    const year = $('yearSelect').value;
    const inYear = planets.filter((p) => year === 'all' || p.disc_year === +year);
    $('yearLabel').textContent = year === 'all' ? 'All' : year;
    $('countLabel').textContent = inYear.length.toLocaleString();
    $('legend').innerHTML = Object.entries(colors)
        .map(
            ([m, c]) =>
                `<span class="legend-item" data-m="${m}" style="cursor:pointer;opacity:${!selected || selected === m ? 1 : 0.4}"><i class="dot" style="background:${c}"></i>${m} (${count(inYear, method, m)})</span>`,
        )
        .join('');
    const x0 = 58,
        y0 = 244,
        w = 640,
        h = 232,
        X = (v) => x0 + ((Math.log10(v) + 1) / 7) * w,
        Y = (v) => y0 - ((Math.log10(v) + 1) / 6) * h;
    let s = '<defs><clipPath id="plotClip"><rect x="58" y="12" width="640" height="232"/></clipPath></defs>';
    ['0.1', '1', '10', '100', '1k', '10k', '100k'].forEach((t, i) => {
        const y = y0 - (i * h) / 6;
        s += `<line class="gridline" x1="${x0}" y1="${y}" x2="${x0 + w}" y2="${y}"/><text class="tick" x="47" y="${y + 4}" text-anchor="end">${t}</text>`;
    });
    ['0.1', '1', '10', '100', '1k', '10k', '100k', '1m'].forEach((t, i) => {
        const x = x0 + (i * w) / 7;
        s += `<line class="gridline" x1="${x}" y1="${y0 - h}" x2="${x}" y2="${y0}"/><text class="tick" x="${x}" y="261" text-anchor="middle">${t}</text>`;
    });
    s +=
        '<text class="axis-label" x="378" y="292" text-anchor="middle">ORBIT PERIOD (EARTH DAYS)</text><text class="axis-label" transform="translate(14 130) rotate(-90)" text-anchor="middle">PLANET MASS (EARTH MASSES)</text><g clip-path="url(#plotClip)">';
    const pts = inYear.filter((p) => p.pl_orbper > 0 && p.pl_bmasse > 0 && (!selected || method(p) === selected));
    const esc = (t) => t.replace(/&/g, '&amp;').replace(/</g, '&lt;');
    for (const p of pts)
        s += `<circle class="point" cx="${X(p.pl_orbper).toFixed(1)}" cy="${Y(p.pl_bmasse).toFixed(1)}" r="2.4" fill="${colors[method(p)]}"><title>${esc(p.pl_name)}</title></circle>`;
    $('scatter').innerHTML = s + '</g>';
    $('plotLabel').textContent = pts.length.toLocaleString();
}
function donut() {
    const C = 2 * Math.PI * 83;
    let angle = 0,
        m = '';
    const data = types.map(([n, c]) => [n, count(planets, type, n), c]);
    for (const [, v, c] of data) {
        const part = v / planets.length;
        m += `<circle cx="110" cy="110" r="83" fill="none" stroke="${c}" stroke-width="15" stroke-dasharray="${C * part} ${C * (1 - part)}" stroke-dashoffset="${-C * angle}"/>`;
        angle += part;
    }
    $('donutSvg').innerHTML = m;
    $('totalPlanets').textContent = planets.length.toLocaleString();
    $('typeList').innerHTML = data
        .map(([n, v, c]) => `<div class="type-row"><b style="color:${c}">${n}</b><span>${v.toLocaleString()}</span></div>`)
        .join('');
}
fetch('data.json')
    .then((r) => {
        if (!r.ok) throw new Error(r.status);
        return r.json();
    })
    .then((d) => {
        planets = d.planets;
        $('asOf').textContent = 'Data as of ' + d.fetched;
        const years = [...new Set(planets.map((p) => p.disc_year).filter(Boolean))].sort((a, b) => b - a);
        $('yearSelect').innerHTML =
            '<option value="all">All years</option>' + years.map((y) => `<option>${y}</option>`).join('');
        $('names').append(...planets.map((p) => new Option(p.pl_name)));
        document
            .querySelectorAll('b[data-m]')
            .forEach(
                (b) => (b.textContent = ((100 * count(planets, method, b.dataset.m)) / planets.length).toFixed(1) + '%'),
            );
        show(planets.reduce((a, b) => (b.disc_year > a.disc_year ? b : a)));
        donut();
        render();
    })
    .catch(() => {
        $('planetInfo').textContent = 'Could not load data.json. Run fetch_data.py and open the site through a web server.';
    });
$('findBtn').onclick = search;
$('planetSearch').onkeydown = (e) => {
    if (e.key === 'Enter') search();
};
$('yearSelect').onchange = render;
// Planet details popup
(() => {
    const box = $('popup');
    const el = (tag, text, cls = '') => Object.assign(document.createElement(tag), { textContent: text, className: cls });
    const num = (v, unit) => (v == null ? 'Unknown' : `${v.toLocaleString('en', { maximumFractionDigits: 2 })} ${unit}`);
    const close = () => (box.hidden = true);

    function open(p) {
        const card = el('div', '', 'card');
        const btn = el('button', '×');
        btn.setAttribute('aria-label', 'Close');
        btn.onclick = close;
        const rows = [
            ['Discovery year', p.disc_year ?? 'Unknown'],
            ['Detection method', p.discoverymethod ?? 'Unknown'],
            ['Planet type', type(p)],
            ['Orbit period', num(p.pl_orbper, 'days')],
            ['Mass', num(p.pl_bmasse, '× Earth')],
            ['Radius', num(p.pl_rade, '× Earth')],
        ];
        card.append(
            btn,
            el('h3', p.pl_name),
            el('div', '', 'bar'),
            ...rows.map(([k, v]) => {
                const d = el('div', '', 'row');
                d.append(el('span', k), el('b', v));
                return d;
            }),
        );
        box.replaceChildren(card);
        box.hidden = false;
    }

    document.addEventListener('click', (e) => {
        const dot = e.target.closest('#scatter .point');
        if (dot) open(planets.find((p) => p.pl_name === dot.textContent));
        else if (e.target === box) close();
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') close();
    });
})();

$('legend').onclick = (e) => {
    const i = e.target.closest('[data-m]');
    if (!i) return;
    selected = selected === i.dataset.m ? null : i.dataset.m;
    render();
};
