import os, sys
import numpy as np
from datetime import timedelta
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data import *

MODE = 'update' if '--update' in sys.argv else 'fetch' if '--fetch' in sys.argv else None
SHOCK = 'ois_1y'
INTER_MEETING = ['2001-09-17', '2008-10-08']
PERIODS = [('1999-2012', '1999', '2013'), ('2013-2019', '2013', '2020'), ('2020-2026', '2020', '2027')]
SCHEME_WAVE = 31

out = build(MODE)

print('sources | %d files under %s | %s' % (len(out['manifest']), RAW, 'new files: ' + ', '.join(out['changed']) if out['changed'] else 'all as recorded in data/manifest.csv'))
for r in out['manifest']:
    print('  %-12s %-32s %s %9d bytes  sha256 %s  %s' % (r['source'] if r['source'] in SOURCES else 'microdata', r['file'], r['retrieved'][:10], int(r['bytes']), r['sha256'][:12], r['note']))
for name, rev in out['revisions'].items():
    print('  data/%s.csv differs from the previous file: %d rows added, %d removed, %d revised' % (name, rev['added'], rev['removed'], rev['revised']))

cal = waves()
uncovered = [(cal[i - 1][2] + timedelta(days=j)).isoformat() for i in range(1, len(cal)) for j in range(1, (cal[i][1] - cal[i - 1][2]).days)]
length = [(e - s).days + 1 for w, s, e in cal]
print('waves | %d waves, %d (%s) to %d (%s), %d to %d days | not starting on a Thursday: %s | days in no wave: %s'
      % (len(cal), cal[0][0], cal[0][1], cal[-1][0], cal[-1][2], min(length), max(length), ', '.join('%d (%s)' % (w, s.strftime('%a')) for w, s, e in cal if s.weekday() != 3), ', '.join(uncovered)))

E = table('events')
day = np.array(E['date'])
regular = ~np.isin(day, INTER_MEETING)
survey = ~np.isnan(E['wave_in'])
print('events | %d meetings, %s to %s, database updated to %s | %d meetings since the first wave, %s to %s'
      % (day.size, day[0], day[-1], out['covered'], survey.sum(), day[survey][0], day[survey][-1]))
for label, sample in [('all meetings without %s' % ' and '.join(INTER_MEETING), regular), ('meetings since the first wave', survey)]:
    print('events | extended database against the 2019 database, full-event window, %s' % label)
    for k in ['ois_3m', 'ois_1y', 'ois_2y', 'de_2y']:
        ok = sample & ~np.isnan(E[k]) & ~np.isnan(E[k + '_2019'])
        gap = np.abs(E[k] - E[k + '_2019'])[ok]
        print('  %-7s %3d meetings | correlation %.3f | equal in %.2f of the meetings | mean absolute gap %.2f basis points | largest %.1f on %s'
              % (k, ok.sum(), np.corrcoef(E[k][ok], E[k + '_2019'][ok])[0, 1], np.mean(gap < 1e-6), gap.mean(), gap.max(), day[ok][np.argmax(gap)]))
print('events | concentration since the first wave, changes in basis points')
for k in ['ois_3m', 'ois_6m', 'ois_1y', 'ois_2y', 'ois_1y_pr', 'ois_1y_pc']:
    c = concentration(E[k][survey])
    print('  %-10s sd %.2f | effective number of events %.1f | largest 3, 5 and 10 events %.2f %.2f %.2f of the sum of squares | year 2022 %.2f'
          % (k, c['sd'], c['effective'], c['top'][0], c['top'][1], c['top'][2], c['share'][np.char.startswith(day[survey], '2022')].sum()))
c = concentration(E[SHOCK][survey])
weight = c['share']
print('  largest %s events: %s' % (SHOCK, ', '.join('%s %+.1f (%.2f)' % (day[survey][i], E[SHOCK][survey][i], weight[i]) for i in np.argsort(-weight)[:7])))
both = (E[SHOCK] != 0) & (E['stoxx50'] != 0) & ~np.isnan(E[SHOCK]) & ~np.isnan(E['stoxx50'])
print('events | %s and stoxx50 with the same sign: %s' % (SHOCK, ' | '.join('%s %.2f of %d' % (name, np.mean(np.sign(E[SHOCK][m]) == np.sign(E['stoxx50'][m])), m.sum())
      for name, a, b in PERIODS for m in [both & (day >= a) & (day < b)])))

lag = E['days_to_next'][survey]
position = E['day_in_wave'][survey]
across = (E['wave_in'][survey] < SCHEME_WAVE) & (E['wave_next'][survey] >= SCHEME_WAVE)
print('timing | meetings by day of the wave in progress: %s' % ', '.join('day %d: %d' % (v, np.sum(position == v)) for v in np.unique(position)))
print('timing | days from a meeting to the start of the next wave: %d to %d, mean %.1f, mean weighted by squared %s %.1f' % (lag.min(), lag.max(), lag.mean(), SHOCK, lag @ weight))
print('timing | squared %s in meetings on the first day of a wave: %.2f' % (SHOCK, weight[position == 0].sum()))
print('timing | squared %s in the %d meetings before wave %d (%s): %.2f | meetings with the next wave under the new intervals: %s'
      % (SHOCK, np.sum(E['wave_in'][survey] < SCHEME_WAVE), SCHEME_WAVE, [s for w, s, e in cal if w == SCHEME_WAVE][0], weight[E['wave_in'][survey] < SCHEME_WAVE].sum(),
         ', '.join('%s %.2f' % (d, v) for d, v in zip(day[survey][across], weight[across]))))

Q = table('quarterly')
qt = np.array(Q['quarter'])
span = lambda k: '%s to %s' % (qt[~np.isnan(Q[k])][0], qt[~np.isnan(Q[k])][-1])
print('quarterly | ' + ' | '.join('%s %s' % (k, span(k)) for k in ['consumption', 'hicp', 'euribor_3m', 'overnight', SHOCK]))
growth = 100.0 * np.diff(np.log(Q['consumption']))
print('quarterly | consumption growth in percent: sd %.2f in 1999Q1-2019Q4, %.2f from 1999Q1 to the end | largest changes: %s'
      % (growth[(qt[1:] >= '1999Q1') & (qt[1:] <= '2019Q4')].std(ddof=1), growth[qt[1:] >= '1999Q1'].std(ddof=1),
         ', '.join('%s %+.1f' % (qt[1:][i], growth[i]) for i in sorted(np.argsort(-np.abs(growth))[:4]))))
has = ~np.isnan(Q[SHOCK])
early = has & (qt < '2020Q1')
print('quarterly | %s summed by quarter: %d quarters, sd %.2f, effective number of quarters %.1f | %d quarters before 2020Q1, sd %.2f, effective number %.1f'
      % (SHOCK, has.sum(), concentration(Q[SHOCK][has])['sd'], concentration(Q[SHOCK][has])['effective'], early.sum(), concentration(Q[SHOCK][early])['sd'], concentration(Q[SHOCK][early])['effective']))
ok = ~np.isnan(Q['euribor_3m']) & ~np.isnan(Q['overnight']) & (qt >= '1999Q1')
spread = (Q['euribor_3m'] - Q['overnight'])[ok]
print('quarterly | euribor_3m against overnight since 1999Q1: correlation of quarterly changes %.3f | spread mean %.2f, largest %.2f in %s'
      % (np.corrcoef(np.diff(Q['euribor_3m'][ok]), np.diff(Q['overnight'][ok]))[0, 1], spread.mean(), spread.max(), qt[ok][np.argmax(spread)]))

S = table('survey_aggregate')
area, group, month = np.array(S['area']), np.array(S['group']), np.array(S['month'])
for a in ['EA6', 'EA11']:
    m = (area == a) & (group != 'all')
    print('survey | %s, %s to %s, %d months | respondents by quintile and month %d to %d | expected income growth in percent, mean over months by quintile: %s | sd over months: %s'
          % (a, min(month[m]), max(month[m]), np.unique(month[m]).size, S['respondents'][m].min(), S['respondents'][m].max(),
             ' '.join('%.2f' % S['income_mean'][m & (group == 'q%d' % j)].mean() for j in range(1, 6)),
             ' '.join('%.2f' % S['income_mean'][m & (group == 'q%d' % j)].std(ddof=1) for j in range(1, 6))))
common = np.intersect1d(month[area == 'EA6'], month[area == 'EA11'])
pick = lambda a, g: np.array([S['income_mean'][(area == a) & (group == g) & (month == t)][0] for t in common])
print('survey | EA11 minus EA6 in the %d common months, %s to %s, mean gap by quintile: %s | correlation of monthly changes: %s'
      % (common.size, common[0], common[-1], ' '.join('%+.2f' % (pick('EA11', 'q%d' % j) - pick('EA6', 'q%d' % j)).mean() for j in range(1, 6)),
         ' '.join('%.2f' % np.corrcoef(np.diff(pick('EA11', 'q%d' % j)), np.diff(pick('EA6', 'q%d' % j)))[0, 1] for j in range(1, 6))))

if 'survey_microdata' not in out['built']:
    print('microdata | no monthly files of the survey under %s, data/survey_microdata.csv not rebuilt' % os.path.join(RAW, 'ces'))
M = table('survey_microdata') if os.path.exists(os.path.join(OUT, 'survey_microdata.csv')) else None
if M is not None:
    marea, mgroup, mwave = np.array(M['area']), np.array(M['group']), M['wave']
    published = {(a, g, w): v for a, g, w, v in zip(area, group, S['wave'], S['income_mean'])}
    for a in ['EA6', 'EA11']:
        cells = [(i, published[(a, mgroup[i], mwave[i])]) for i in np.flatnonzero(marea == a) if (a, mgroup[i], mwave[i]) in published]
        gap = np.array([M['income_mean'][i] - v for i, v in cells])
        differ = sorted(set(int(mwave[i]) for i, v in cells if round(M['income_mean'][i], 1) != v))
        print('microdata | %s, waves %d to %d | income_mean against the published mean: %d of %d cells equal after rounding, largest gap %.2f, waves that differ: %s'
              % (a, mwave[marea == a].min(), mwave[marea == a].max(), len(cells) - sum(round(M['income_mean'][i], 1) != v for i, v in cells), len(cells), np.abs(gap).max(), ', '.join(map(str, differ)) or 'none'))
    whole = (marea == 'EA6') & (mgroup == 'all')
    parts = [whole & (mwave < SCHEME_WAVE), whole & (mwave >= SCHEME_WAVE)]
    print('microdata | EA6 before and from wave %d | distributions that sum to 100 over respondents %s | all on one interval %s | point forecast equal to zero %s | probability of a rise of 8 percent or more %s, of a fall of 8 percent or more %s'
          % (SCHEME_WAVE, ' '.join('%.2f' % (M['distributions'][m] / M['respondents'][m]).mean() for m in parts), ' '.join('%.2f' % M['one_interval'][m].mean() for m in parts),
             ' '.join('%.2f' % M['income_zero'][m].mean() for m in parts), ' '.join('%.1f' % M['up_8'][m].mean() for m in parts), ' '.join('%.1f' % M['down_8'][m].mean() for m in parts)))
    print('microdata | EA6 at waves %d and %d | probability of a rise of 8 percent or more %s | of a fall of 8 percent or more %s'
          % (SCHEME_WAVE - 1, SCHEME_WAVE, ' '.join('%.1f' % M['up_8'][whole & (mwave == t)][0] for t in (SCHEME_WAVE - 1, SCHEME_WAVE)), ' '.join('%.1f' % M['down_8'][whole & (mwave == t)][0] for t in (SCHEME_WAVE - 1, SCHEME_WAVE))))
    liquid = [(marea == 'EA11') & (mgroup == g) & (mwave >= SCHEME_WAVE) for g in ('l0', 'l1')]
    print('microdata | EA11 from wave %d, without and with sufficient liquidity | weighted share of respondents %s | distributions that sum to 100, smallest number in a wave %s | probability of a rise of 8 percent or more %s, of a fall of 8 percent or more %s'
          % (SCHEME_WAVE, ' '.join('%.3f' % M['share'][m].mean() for m in liquid), ' '.join('%d' % M['distributions'][m].min() for m in liquid),
             ' '.join('%.1f' % M['up_8'][m].mean() for m in liquid), ' '.join('%.1f' % M['down_8'][m].mean() for m in liquid)))

if 'survey_labour' not in out['built']:
    print('labour | no monthly files of the survey under %s, data/survey_labour.csv not rebuilt' % os.path.join(RAW, 'ces'))
L = table('survey_labour') if os.path.exists(os.path.join(OUT, 'survey_labour.csv')) else None
if L is not None:
    larea, lgroup, lwave = np.array(L['area']), np.array(L['group']), L['wave']
    whole = (larea == 'EA11') & (lgroup == 'all')
    asked = whole & ~np.isnan(L['loss_stated'])
    print('labour | EA11, employment status in %d waves from %d to %d | stated probabilities in %s | respondents by wave: employed %d to %d, unemployed %d to %d'
          % (whole.sum(), lwave[whole].min(), lwave[whole].max(), '%d waves from %d to %d' % (asked.sum(), lwave[asked].min(), lwave[asked].max()) if asked.any() else 'no wave',
             L['employed'][whole].min(), L['employed'][whole].max(), L['unemployed'][whole].min(), L['unemployed'][whole].max()))
    for g, name in [('all', 'all respondents'), ('l0', 'without sufficient liquidity'), ('l1', 'with sufficient liquidity')]:
        m = (larea == 'EA11') & (lgroup == g) & (lwave >= SCHEME_WAVE) & ~np.isnan(L['loss_stated']) & ~np.isnan(L['loss_within_3']) & ~np.isnan(L['finding_within_3'])
        if m.any():
            print('labour | EA11 %s, mean over %d quarterly waves from wave %d | unemployed in the labour force %.1f | job loss within 3 months: stated %.1f, unemployed in one of the 3 following waves %.2f, unemployed or out of the labour force without being retired %.2f, unemployed 3 waves later %.2f | job finding within 3 months: stated %.1f, employed in one of the 3 following waves %.1f, employed 3 waves later %.1f'
                  % (name, m.sum(), SCHEME_WAVE, L['unemployment'][m].mean(), L['loss_stated'][m].mean(), L['loss_within_3'][m].mean(), L['exit_within_3'][m].mean(), L['loss_3'][m].mean(), L['finding_stated'][m].mean(),
                     L['finding_within_3'][m].mean(), L['finding_3'][m].mean()))
