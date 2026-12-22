import csv, glob, hashlib, math, os, re, subprocess, urllib.error, urllib.request, zipfile
import xml.etree.ElementTree as ET
from array import array
from datetime import date, datetime, timedelta, timezone
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'data')
RAW = os.environ.get('HANK_DATA', os.path.join(os.path.expanduser('~'), 'HANK_data'))
ECB = 'https://data-api.ecb.europa.eu/service/data/'
ESTAT = 'https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/'
SOURCES = dict(
    events=('EA-EMPD.xlsx', 'https://www.ecb.europa.eu/pub/pdf/other/Dataset_EA-MPD.xlsx'),
    events_2019=('EA-MPD.xlsx', 'https://www.ecb.europa.eu/pub/pdf/annex/Dataset_EA-MPD.xlsx'),
    accounts=('namq_10_gdp.csv', ESTAT + 'namq_10_gdp/Q.CLV20_MEUR+CP_MEUR.SCA.P31_S14_S15+B1GQ.EA20?format=SDMX-CSV'),
    prices=('hicp.csv', ECB + 'HICP/M.U2.N+Y.000000.4D0+4F0.INX?format=csvdata&detail=dataonly'),
    euribor=('euribor_3m.csv', ECB + 'FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA?format=csvdata&detail=dataonly'),
    eonia=('eonia.csv', ECB + 'FM/M.U2.EUR.4F.MM.EONIA.HSTA?format=csvdata&detail=dataonly'),
    estr=('estr.csv', ECB + 'EST/B.EU000A2X2A25.WT?format=csvdata&detail=dataonly'),
    survey=('ces_aggregate.csv', ECB + 'CES/M.Z17+Z18+BE+DE+ES+FR+IT+NL.ALL+INC_Q_1+INC_Q_2+INC_Q_3+INC_Q_4+INC_Q_5.T.C1120+C3210+C3220+C6020+C6120..?format=csvdata&detail=dataonly'),
    guide=('ces_microdata_guide.pdf', 'https://www.ecb.europa.eu/stats/ecb_surveys/consumer_exp_survey/shared/pdf/ecb.CES_microdata_guide.en.pdf'),
)
MANIFEST = ['source', 'file', 'retrieved', 'note', 'bytes', 'sha256', 'url']
EVENTS = ['date', 'time', 'quarter', 'wave_in', 'day_in_wave', 'wave_next', 'days_to_next', 'ois_1m', 'ois_3m', 'ois_6m', 'ois_1y', 'ois_2y', 'de_2y', 'stoxx50',
          'ois_1y_pr', 'stoxx50_pr', 'ois_1y_pc', 'stoxx50_pc', 'ois_3m_2019', 'ois_1y_2019', 'ois_2y_2019', 'de_2y_2019', 'stoxx50_2019', 'non_regular_day']
QUARTERLY = ['quarter', 'consumption', 'consumption_nominal', 'gdp', 'gdp_nominal', 'hicp', 'hicp_unadjusted', 'euribor_3m', 'overnight', 'meetings',
             'ois_3m', 'ois_6m', 'ois_1y', 'ois_2y', 'stoxx50']
SURVEY = ['month', 'wave', 'area', 'group', 'respondents', 'income_mean', 'income_median', 'income_up', 'income_down', 'income_same', 'inflation_mean', 'inflation_median',
          'spending_mean', 'spending_median', 'spending_past_mean', 'spending_past_median']
INTERVALS = ['up_8', 'up_4_8', 'up_2_4', 'up_0_2', 'down_0_2', 'down_2_4', 'down_4_8', 'down_8']
MICRODATA = ['month', 'wave', 'area', 'group', 'respondents', 'income_mean', 'income_zero', 'distributions', 'one_interval'] + INTERVALS + ['share']
LABOUR = ['month', 'wave', 'area', 'group', 'employed', 'unemployed', 'unemployment', 'loss_stated', 'finding_stated', 'loss_1', 'loss_1_seen', 'finding_1', 'finding_1_seen',
          'loss_3', 'loss_3_seen', 'loss_within_3', 'loss_within_3_seen', 'finding_3', 'finding_3_seen', 'exit_within_3', 'finding_within_3', 'finding_within_3_seen']
TABLES = dict(events=(EVENTS, 1), quarterly=(QUARTERLY, 1), survey_aggregate=(SURVEY, 4), survey_microdata=(MICRODATA, 4), survey_labour=(LABOUR, 4))
WINDOW = dict(ois_1m='OIS_1M', ois_3m='OIS_3M', ois_6m='OIS_6M', ois_1y='OIS_1Y', ois_2y='OIS_2Y', de_2y='DE2Y', stoxx50='STOXX50E')
WINDOW_2019 = dict(ois_3m_2019='OIS_3M', ois_1y_2019='OIS_1Y', ois_2y_2019='OIS_2Y', de_2y_2019='DE2Y', stoxx50_2019='STOXX50')
ACCOUNTS = dict(consumption=('P31_S14_S15', 'CLV20_MEUR'), consumption_nominal=('P31_S14_S15', 'CP_MEUR'), gdp=('B1GQ', 'CLV20_MEUR'), gdp_nominal=('B1GQ', 'CP_MEUR'))
ANSWERS = dict(respondents=('C3220', 'NUM_VAR', 'UN'), income_mean=('C3220', 'NUM_VAR', 'WA'), income_median=('C3220', 'NUM_VAR', 'WM'),
               income_up=('C3210', 'INC', 'WS'), income_down=('C3210', 'DEC', 'WS'), income_same=('C3210', 'UNCH', 'WS'),
               inflation_mean=('C1120', 'NUM_VAR', 'WA'), inflation_median=('C1120', 'NUM_VAR', 'WM'), spending_mean=('C6120', 'NUM_VAR', 'WA'),
               spending_median=('C6120', 'NUM_VAR', 'WM'), spending_past_mean=('C6020', 'NUM_VAR', 'WA'), spending_past_median=('C6020', 'NUM_VAR', 'WM'))
AREAS = dict(Z17='EA6', Z18='EA11', BE='BE', DE='DE', ES='ES', FR='FR', IT='IT', NL='NL')
ESTR_SPREAD = 0.085
ESTR_START = '2019Q4'
SURVEY_PAGE = 'https://www.ecb.europa.eu/stats/ecb_surveys/consumer_exp_survey/html/data_methodological.en.html'
SIX = ['BE', 'DE', 'ES', 'FR', 'IT', 'NL']
ANSWERED = ['a0030', 'b7040_quintile', 'wgt', 'c3220'] + ['c3250_%d' % j for j in range(1, 9)] + ['c3251_%d' % j for j in range(1, 11)] + ['c7010']
FOLLOWED = ['a0030', 'wgt_q', 'emp_status_q', 'q2352', 'q2302']
GROUPS = ['all', 'q1', 'q2', 'q3', 'q4', 'q5', 'l0', 'l1']
WITHOUT_WORK = (2, 4)
TAILS = (0.02, 0.98)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def download(url, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + '.part'
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'}), timeout=60) as r, open(part, 'wb') as f:
                f.write(r.read())
            break
        except urllib.error.HTTPError:
            raise
        except OSError:
            if attempt == 2:
                subprocess.run(['curl', '-fsSL', '--max-time', '300', '-A', 'Mozilla/5.0', '-o', part, url], check=True)
    os.replace(part, path)


def number(v):
    if v is None or (isinstance(v, float) and v != v):
        return ''
    return '%.12g' % v if isinstance(v, float) else str(v)


def read_csv(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(fields)
        for r in rows:
            w.writerow([number(r.get(k)) for k in fields])


def table(name):
    rows = read_csv(os.path.join(OUT, name + '.csv'))
    out = {}
    for k in rows[0]:
        col = [r[k] for r in rows]
        try:
            out[k] = np.array([float(v) if v != '' else np.nan for v in col])
        except ValueError:
            out[k] = col
    return out


def read_xlsx(path, sheet):
    m = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    rel = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'
    with zipfile.ZipFile(path) as z:
        rid = [s.get(rel) for s in ET.fromstring(z.read('xl/workbook.xml')).iter(m + 'sheet') if s.get('name') == sheet][0]
        target = [r.get('Target') for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels')) if r.get('Id') == rid][0]
        target = target[1:] if target.startswith('/') else 'xl/' + target
        strings = []
        if 'xl/sharedStrings.xml' in z.namelist():
            strings = [''.join(t.text or '' for t in si.iter(m + 't')) for si in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        cells = []
        for row in ET.fromstring(z.read(target)).iter(m + 'row'):
            line, j = {}, 0
            for c in row.iter(m + 'c'):
                if c.get('r') is None:
                    j += 1
                else:
                    j = 0
                    for ch in re.match('[A-Z]+', c.get('r')).group(0):
                        j = 26 * j + ord(ch) - 64
                v, kind = c.find(m + 'v'), c.get('t')
                if kind == 'inlineStr':
                    line[j - 1] = ''.join(t.text or '' for t in c.iter(m + 't'))
                elif v is None or v.text is None:
                    continue
                elif kind == 's':
                    line[j - 1] = strings[int(v.text)]
                elif kind in ('str', 'e', 'b'):
                    line[j - 1] = v.text
                else:
                    line[j - 1] = float(v.text)
            cells.append(line)
    width = 1 + max(max(line) for line in cells if line)
    return [[line.get(j) for j in range(width)] for line in cells]


def excel_time(v):
    if isinstance(v, float):
        return datetime(1899, 12, 30) + timedelta(minutes=round(v * 1440))
    for form in ('%d/%m/%Y', '%Y-%m-%d', '%Y-%m-%d %H:%M:%S'):
        try:
            return datetime.strptime(str(v).strip(), form)
        except ValueError:
            pass
    raise ValueError('date not recognised: %r' % (v,))


def real(v):
    return v if isinstance(v, float) else None


def updated(path):
    for line in read_xlsx(path, 'Notes'):
        for v in line:
            if isinstance(v, str) and re.search('last update', v, re.I):
                return v.strip(' *')
    return ''


def note(path):
    if path.endswith('.xlsx'):
        return updated(path)
    if path.endswith('.csv'):
        rows = read_csv(path)
        if 'LAST UPDATE' in rows[0]:
            return 'last update ' + rows[0]['LAST UPDATE']
        return 'observations to ' + max(r['TIME_PERIOD'] for r in rows)
    return ''


def collect(mode=None):
    path = os.path.join(OUT, 'manifest.csv')
    man = {r['source']: r for r in read_csv(path)} if os.path.exists(path) else {}
    now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    files, changed = {}, []
    for name, (file, url) in SOURCES.items():
        row = man.get(name)
        local = os.path.join(RAW, row['retrieved'][:10], file) if row else None
        if row and mode != 'update' and os.path.exists(local):
            if sha256(local) != row['sha256']:
                raise SystemExit('%s does not match data/manifest.csv' % local)
            files[name] = local
            continue
        if mode is None:
            raise SystemExit('%s is not in %s: run with --fetch' % (file, RAW))
        new = os.path.join(RAW, now[:10], file)
        download(url, new)
        digest = sha256(new)
        if row and digest == row['sha256']:
            if new != local:
                os.makedirs(os.path.dirname(local), exist_ok=True)
                os.replace(new, local)
            files[name] = local
            continue
        if row and mode == 'fetch':
            raise SystemExit('%s differs from the file of %s recorded in data/manifest.csv: run with --update to adopt it' % (file, row['retrieved'][:10]))
        man[name] = dict(source=name, file=file, retrieved=now, note=note(new), bytes=os.path.getsize(new), sha256=digest, url=url)
        files[name] = new
        changed.append(name)
    return files, changed, man


def series(path, by):
    out = {}
    for r in read_csv(path):
        if r['OBS_VALUE'] not in ('', 'NaN'):
            out.setdefault(tuple(r[k] for k in by), {})[r['TIME_PERIOD']] = float(r['OBS_VALUE'])
    return out


def quarter(d):
    return '%dQ%d' % (d.year, (d.month - 1) // 3 + 1)


def quarters(first, last):
    y, k = int(first[:4]), int(first[5])
    out = []
    while '%dQ%d' % (y, k) <= last:
        out.append('%dQ%d' % (y, k))
        y, k = (y, k + 1) if k < 4 else (y + 1, 1)
    return out


def quarter_end(q):
    y, k = int(q[:4]), int(q[5])
    return date(y + (k == 4), 3 * k % 12 + 1, 1) - timedelta(days=1)


def quarterly_mean(monthly, q):
    y, k = int(q[:4]), int(q[5])
    v = [monthly.get('%d-%02d' % (y, 3 * k - 2 + j)) for j in range(3)]
    return None if None in v else sum(v) / 3.0


def waves():
    return [(int(r['wave']), date.fromisoformat(r['start']), date.fromisoformat(r['end'])) for r in read_csv(os.path.join(OUT, 'waves.csv'))]


def wave_of_month(month):
    return 12 * (int(month[:4]) - 2020) + int(month[5:7])


def policy_events(path):
    rows = read_xlsx(path, 'EA-EMPD')
    col = {str(h).strip(): j for j, h in enumerate(rows[0]) if h is not None}
    ev, last = {}, None
    for r in rows[1:]:
        if r[col['Date_time']] is None:
            continue
        when = excel_time(r[col['Date_time']])
        last = when if last is None or when > last else last
        kind = str(r[col['Event_type']]).strip()
        if kind.startswith('GC_'):
            ev.setdefault(when.date(), {})[kind[3:]] = dict({k: r[j] for k, j in col.items()}, when=when)
    stamp = re.search(r'\d{4}-\d{2}-\d{2}', updated(path))
    return ev, date.fromisoformat(stamp.group(0)) if stamp else last.date()


def policy_events_2019(path):
    rows = read_xlsx(path, 'Monetary Event Window')
    col = {str(h).strip(): j for j, h in enumerate(rows[0]) if h is not None}
    return {excel_time(r[col['date']]).date(): {k: r[j] for k, j in col.items()} for r in rows[1:] if r[col['date']] is not None}


def events_table(files):
    ev, covered = policy_events(files['events'])
    old = policy_events_2019(files['events_2019'])
    cal = waves()
    rows = []
    for d in sorted(ev):
        me, pr, pc, o = ev[d]['ME'], ev[d].get('PR', {}), ev[d].get('PC', {}), old.get(d, {})
        row = dict(date=d.isoformat(), time=pr.get('when', me['when']).strftime('%H:%M'), quarter=quarter(d), non_regular_day=int(me['Non_regular_trading_day'] or 0),
                   ois_1y_pr=real(pr.get('OIS_1Y')), stoxx50_pr=real(pr.get('STOXX50E')), ois_1y_pc=real(pc.get('OIS_1Y')), stoxx50_pc=real(pc.get('STOXX50E')))
        row.update({k: real(me[c]) for k, c in WINDOW.items()})
        row.update({k: real(o.get(c)) for k, c in WINDOW_2019.items()})
        inside = [(w, s) for w, s, e in cal if s <= d <= e]
        ahead = [(w, s) for w, s, e in cal if s > d]
        if inside:
            row.update(wave_in=inside[0][0], day_in_wave=(d - inside[0][1]).days)
        if ahead and d >= cal[0][1]:
            row.update(wave_next=ahead[0][0], days_to_next=(ahead[0][1] - d).days)
        rows.append(row)
    return rows, covered


def quarterly_table(files, events, covered):
    acc = series(files['accounts'], ['na_item', 'unit'])
    hicp = series(files['prices'], ['ADJUSTMENT'])
    euribor = series(files['euribor'], ['FREQ'])[('M',)]
    eonia = series(files['eonia'], ['FREQ'])[('M',)]
    estr = series(files['estr'], ['FREQ'])[('B',)]
    daily = {}
    for day in sorted(estr):
        daily.setdefault(quarter(date.fromisoformat(day)), []).append(estr[day])
    last_day = date.fromisoformat(max(estr))
    span = sorted(acc[ACCOUNTS['consumption']])
    first = min(e['quarter'] for e in events)
    rows = []
    for q in quarters(span[0].replace('-', ''), span[-1].replace('-', '')):
        row = dict(quarter=q, hicp=quarterly_mean(hicp[('Y',)], q), hicp_unadjusted=quarterly_mean(hicp[('N',)], q), euribor_3m=quarterly_mean(euribor, q))
        row.update({k: acc[key].get(q[:4] + '-' + q[4:]) for k, key in ACCOUNTS.items()})
        if q < ESTR_START:
            row['overnight'] = quarterly_mean(eonia, q)
        elif q in daily and last_day > quarter_end(q):
            row['overnight'] = sum(daily[q]) / len(daily[q]) + ESTR_SPREAD
        if first <= q and quarter_end(q) <= covered:
            inside = [e for e in events if e['quarter'] == q]
            row['meetings'] = len(inside)
            for k in ['ois_3m', 'ois_6m', 'ois_1y', 'ois_2y', 'stoxx50']:
                row[k] = None if any(e[k] is None for e in inside) else float(sum(e[k] for e in inside))
        rows.append(row)
    return rows


def survey_table(files):
    s = series(files['survey'], ['REF_AREA', 'CES_BREAKDOWN', 'CES_VARIABLE', 'CES_ANSWER', 'CES_DENOM'])
    rows = []
    for area in AREAS:
        for g, group in enumerate(['ALL'] + ['INC_Q_%d' % j for j in range(1, 6)]):
            for month in sorted(s.get((area, group) + ANSWERS['income_mean'], {})):
                row = dict(month=month, wave=wave_of_month(month), area=AREAS[area], group='q%d' % g if g else 'all')
                row.update({k: s.get((area, group) + key, {}).get(month) for k, key in ANSWERS.items()})
                row['respondents'] = None if row['respondents'] is None else int(row['respondents'])
                rows.append(row)
    return rows


def month_of_wave(wave):
    return '%d-%02d' % (2020 + (wave - 1) // 12, (wave - 1) % 12 + 1)


def read_microdata(path):
    with open(path, newline='', encoding='utf-8-sig') as f:
        rows = csv.reader(f)
        col = {c.strip().lower(): j for j, c in enumerate(next(rows))}
        fields = next((names for names in (ANSWERED, FOLLOWED) if all(c in col for c in names)), None)
        if fields is None:
            return None
        keep = [col[c] for c in fields] + ([col.get('emp_status')] if fields is ANSWERED else [])
        who, country, values = [], [], array('d')
        for r in rows:
            who.append(r[col['a0010']])
            country.append(r[col['a0020']])
            values.extend(float(r[j]) if j is not None and r[j] != '' else math.nan for j in keep)
    return fields is FOLLOWED, who, np.array(country), np.frombuffer(values).reshape(len(who), len(keep))


def weighted_quantile(x, w, q):
    order = np.argsort(x, kind='stable')
    share = np.cumsum(w[order]) / np.sum(w[order])
    return x[order][min(np.searchsorted(share, q, side='left'), x.size - 1)]


def total(a):
    return math.fsum(a.tolist())


def member(g, quintile, liquid):
    return True if g == 0 else quintile == g if g < 6 else liquid == g - 6


def microdata_rows(country, v):
    wave, quintile, w, x = v[:, 0], v[:, 1], v[:, 2], v[:, 3]
    old, new, liquid = v[:, 4:12], v[:, 12:22], v[:, 22]
    recent = ~np.isnan(new).any(1)
    p = np.where(recent[:, None], np.column_stack([new[:, 0] + new[:, 1], new[:, 2:8], new[:, 8] + new[:, 9]]), old)
    valid = np.abs(p.sum(1) - 100.0) < 1e-6
    single = np.where(recent, np.nan_to_num(new).max(1), np.nan_to_num(old).max(1)) >= 100.0
    answered = ~np.isnan(x)
    trimmed = x.copy()
    for t in np.unique(wave):
        for c in np.unique(country[wave == t]):
            cell = (wave == t) & (country == c) & answered
            trimmed[cell] = np.clip(x[cell], weighted_quantile(x[cell], w[cell], TAILS[0]), weighted_quantile(x[cell], w[cell], TAILS[1]))
    rows = []
    for t in np.unique(wave):
        for area, members in [('EA6', np.isin(country, SIX)), ('EA11', np.ones(country.size, bool))]:
            if area == 'EA11' and np.unique(country[wave == t]).size < 11:
                continue
            whole = (wave == t) & members & answered
            for g, name in enumerate(GROUPS):
                m = whole & member(g, quintile, liquid)
                d = m & valid
                row = dict(month=month_of_wave(int(t)), wave=int(t), area=area, group=name, respondents=int(m.sum()), distributions=int(d.sum()), share=total(w[m]) / total(w[whole]),
                           income_mean=total(trimmed[m] * w[m]) / total(w[m]), income_zero=total(w[m & (x == 0.0)]) / total(w[m]), one_interval=total(w[d & single]) / total(w[d]))
                row.update({k: total(p[d, j] * w[d]) / total(w[d]) for j, k in enumerate(INTERVALS)})
                rows.append(row)
    return rows


def average(x, w, m):
    m = m & ~np.isnan(x)
    return total(x[m] * w[m]) / total(w[m]) if m.any() else None


def labour_rows(monthly, followed):
    index = {}
    for who, country, v in monthly + followed:
        for i in who:
            index.setdefault(i, len(index))
    span = int(max(v[:, 0].max() for who, country, v in monthly + followed)) + 4
    status = np.zeros((len(index), span), np.int8)
    quintile = np.zeros((len(index), span), np.int8)
    liquid = np.full((len(index), span), -1, np.int8)
    nation = np.empty(len(index), 'U2')
    parts = []
    for who, country, v in monthly:
        n, t = np.array([index[i] for i in who]), v[:, 0].astype(int)
        nation[n] = country
        quintile[n, t] = np.nan_to_num(v[:, 1])
        liquid[n, t] = np.nan_to_num(v[:, 3], nan=-1.0)
        known = ~np.isnan(v[:, 4])
        parts.append((n[known], t[known], v[known, 4], v[known, 2], np.full(known.sum(), np.nan), np.full(known.sum(), np.nan)))
    for who, country, v in followed:
        n, t = np.array([index[i] for i in who]), v[:, 0].astype(int)
        nation[n] = country
        known = ~np.isnan(v[:, 2])
        stated = np.where(v[:, 3:5] < 0.0, np.nan, v[:, 3:5])
        parts.append((n[known], t[known], v[known, 2], v[known, 1], stated[known, 0], stated[known, 1]))
    who, wave, state, weight, loss, finding = (np.concatenate([part[j] for part in parts]) for j in range(6))
    status[who, wave] = state
    rows = []
    for t in np.unique(wave):
        at = np.flatnonzero(wave == t)
        n, s, w = who[at], state[at], weight[at]
        after = [status[n, t + k] for k in (1, 2, 3)]
        home = nation[n]
        for area, members in [('EA6', np.isin(home, SIX)), ('EA11', np.ones(at.size, bool))]:
            if area == 'EA11' and np.unique(home).size < 11:
                continue
            for g, name in enumerate(GROUPS):
                m = members & member(g, quintile[n, t], liquid[n, t])
                e, u = m & (s == 1), m & (s == 2)
                if not (e | u).any():
                    continue
                row = dict(month=month_of_wave(int(t)), wave=int(t), area=area, group=name, employed=int(e.sum()), unemployed=int(u.sum()), unemployment=100.0 * total(w[u]) / total(w[e | u]),
                           loss_stated=average(loss[at], w, e), finding_stated=average(finding[at], w, u))
                seen = [a > 0 for a in after]
                every = seen[0] & seen[1] & seen[2]
                cases = [('loss_1', e & seen[0], after[0] == 2), ('finding_1', u & seen[0], after[0] == 1), ('loss_3', e & seen[2], after[2] == 2),
                         ('loss_within_3', e & every, (after[0] == 2) | (after[1] == 2) | (after[2] == 2)), ('finding_3', u & seen[2], after[2] == 1),
                         ('exit_within_3', e & every, np.isin(after[0], WITHOUT_WORK) | np.isin(after[1], WITHOUT_WORK) | np.isin(after[2], WITHOUT_WORK)),
                         ('finding_within_3', u & every, (after[0] == 1) | (after[1] == 1) | (after[2] == 1))]
                for k, base, hit in cases:
                    row[k + '_seen'] = int(base.sum())
                    row[k] = 100.0 * total(w[base & hit]) / total(w[base]) if base.any() else None
                rows.append(row)
    return rows


def microdata_table(man, mode, changed, now):
    rows, monthly, followed = [], [], []
    for path in sorted(glob.glob(os.path.join(RAW, 'ces', '*.csv'))):
        name, digest = os.path.basename(path), sha256(path)
        if name in man and man[name]['sha256'] != digest and mode != 'update':
            raise SystemExit('%s differs from the file recorded in data/manifest.csv: run with --update to adopt it' % path)
        read = read_microdata(path)
        if read is None:
            continue
        quarterly, who, country, v = read
        if name not in man or man[name]['sha256'] != digest:
            waves_read = np.unique(v[:, 0])
            man[name] = dict(source=name, file=name, retrieved=now, note='waves %d to %d, %d rows' % (waves_read[0], waves_read[-1], len(who)), bytes=os.path.getsize(path), sha256=digest, url=SURVEY_PAGE)
            changed.append(name)
        if quarterly:
            followed.append((who, country, v))
        else:
            rows += microdata_rows(country, v)
            monthly.append((who, country, v[:, [0, 1, 2, 22, 23]]))
    order = dict(EA6=0, EA11=1)
    key = lambda r: (order[r['area']], r['group'], r['wave'])
    return sorted(rows, key=key), sorted(labour_rows(monthly, followed), key=key) if monthly else []


def build(mode=None):
    now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    files, changed, man = collect(mode)
    events, covered = events_table(files)
    micro, labour = microdata_table(man, mode, changed, now)
    rows = dict(events=events, quarterly=quarterly_table(files, events, covered), survey_aggregate=survey_table(files), survey_microdata=micro, survey_labour=labour)
    if changed:
        write_csv(os.path.join(OUT, 'manifest.csv'), MANIFEST, [man[k] for k in SOURCES] + [man[k] for k in sorted(man) if k not in SOURCES])
    man = [man[k] for k in SOURCES] + [man[k] for k in sorted(man) if k not in SOURCES]
    revisions = {}
    for name, (fields, key) in TABLES.items():
        path = os.path.join(OUT, name + '.csv')
        if not rows[name]:
            continue
        before = open(path, encoding='utf-8').read().splitlines() if os.path.exists(path) else None
        write_csv(path, fields, rows[name])
        after = open(path, encoding='utf-8').read().splitlines()
        if before is not None and before != after:
            a, b = ({tuple(line.split(',')[:key]): line for line in lines[1:]} for lines in (before, after))
            revisions[name] = dict(added=len(set(b) - set(a)), removed=len(set(a) - set(b)), revised=sum(a[k] != b[k] for k in set(a) & set(b)))
    return dict(files=files, changed=changed, manifest=man, covered=covered, revisions=revisions, built=[name for name in TABLES if rows[name]])


def concentration(x):
    x = np.asarray(x, float)
    share = x ** 2 / np.sum(x ** 2)
    top = np.sort(share)[::-1]
    return dict(sd=float(np.std(x, ddof=1)), effective=float(1.0 / np.sum(share ** 2)), top=[float(top[:n].sum()) for n in (3, 5, 10)], share=share)
