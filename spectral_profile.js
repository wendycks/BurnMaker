/**
 * ASPRS 2026 GeoChallenge - BurnMaker
 * Module: Spectral Curves of Burned vs. Unburned Land by NLCD Class
 * Platform: Google Earth Engine (JavaScript Code Editor)
 *
 * Purpose:
 *  Show how burned and unburned land differ across the ten Sentinel-2 bands the models
 *  use, for each major land-cover type, using the same post-fire (t0) images as the
 *  test set. The output CSV drives the spectral-curve figures in the StoryMap.
 *
 * Method:
 *  1. Each test fire (TEST_FIRES: fire ID + t0 date, taken from the test image file
 *     names) is matched to its MTBS perimeter and labelled with its dominant NLCD class
 *     and the share of the perimeter that class covers. Land cover comes from the
 *     Annual NLCD map for the year before the fire, so it describes the land before
 *     it burned.
 *  2. Fires are kept only if the t0 image is 3-120 days after ignition. For each NLCD
 *     class covering >= 50% of a perimeter, the fire with the clearest burn at t0 is
 *     picked (largest NBR contrast: mean NBR of the unburned ring minus mean NBR inside
 *     the perimeter). Up to three extra wetland fires, Pine Gulch (CO) and First Point
 *     (FL) are added; fires in EXCLUDE_IDS are skipped.
 *  3. On each t0 image (COPERNICUS/S2_SR_HARMONIZED, SCL-masked for no data, cloud,
 *     shadow, cirrus and snow), mean, SD and pixel count of reflectance per band for:
 *       burned  = inside the perimeter, 60 m in from the edge, same NLCD class only
 *       control = a 500-2000 m ring outside the perimeter, same NLCD class only
 *  First Point has no perimeter: burned = dNBR > 0.1 within 6 km of the NIFC incident
 *  point, control = |dNBR| < 0.05, with water removed using the Sentinel-2 SCL water
 *  class on both dates (the fire burned exposed lake bed). Its class is set by hand
 *  (NLCD 95). This describes its spectra only; it is not a reference for scoring.
 *
 * Inputs:
 *  TEST_FIRES (pasted below; made by list_test_fires.py from the test image folder),
 *  MTBS burned area boundaries (public GEE asset), Annual NLCD land cover (public
 *  community asset). To use your own perimeters, set PERIM_ASSET to
 *  'projects/YOUR_PROJECT/assets/YOUR_FIRE_PERIMETERS' and match the column names.
 *
 * Outputs (Google Drive, folder DRIVE_FOLDER):
 *  fire_spectral_curves_nlcd.csv  one row per fire x zone: band means/SDs, pixel count,
 *                                 NLCD class and share, acres, date, how each zone was made
 *  fire_spectral_scenes.csv       the Sentinel-2 product IDs and tiles behind each curve
 *
 * How to run:
 *  1. Run list_test_fires.py on your test folder and paste its TEST_FIRES block below.
 *  2. Run the script (one stage, no asset to build first). Check the Console: fires
 *     matched, fires dropped by the t0 window, and the final picks.
 *  3. Start both export tasks in the Tasks tab, then plot with plot_spectra_with_t0.py.
 */

// ---- paste the contents of test_fires_for_gee.js here (replaces this line) ----
var TEST_FIRES = [   // [fire id, t0 date] from the image file names
  ['AL3274708707120221010', '2022-11-18'],
  ['AR3435309394120211128', '2021-12-12'],
  ['AZ3135511114320210620', '2021-08-07'],
  ['AZ3150111115820230701', '2023-07-18'],
  ['AZ3156711162120220326', '2022-04-14'],
  ['AZ3157311042320230627', '2023-07-08'],
  ['AZ3184911157420220611', '2022-07-23'],
  ['AZ3193710994220250428', '2025-05-20'],
  ['AZ3207411009320210620', '2021-07-13'],
  ['AZ3223811002920210615', '2021-07-08'],
  ['AZ3255211019320200816', '2020-09-06'],
  ['AZ3268811247420230622', '2023-08-10'],
  ['AZ3281311451120230629', '2023-07-26'],
  ['AZ3309811135620200529', '2020-06-18'],
  ['AZ3316611066420210601', '2021-07-18'],
  ['AZ3319211026120210628', '2021-08-17'],
  ['AZ3321211112420210604', '2021-08-07'],
  ['AZ3323511112720240901', '2024-10-15'],
  ['AZ3334911044820240711', '2024-08-21'],
  ['AZ3338811039120200713', '2020-08-22'],
  ['AZ3340111118220240724', '2024-08-11'],
  ['AZ3355810909320200818', '2020-12-15'],
  ['AZ3356011090420200818', '2020-10-01'],
  ['AZ3377910921420230710', '2023-08-19'],
  ['AZ3380711305020200525', '2020-06-06'],
  ['AZ3384911150820230722', '2023-09-19'],
  ['AZ3414511212920240831', '2024-10-03'],
  ['AZ3426711199920240831', '2024-09-28'],
  ['AZ3429911118120240829', '2024-11-24'],
  ['AZ3442311138820240829', '2024-11-24'],
  ['AZ3445811095220230904', '2023-11-15'],
  ['AZ3450511101720240708', '2024-09-15'],
  ['AZ3487011327120220701', '2022-07-16'],
  ['AZ3494211216220210619', '2021-09-14'],
  ['AZ3500811387920200817', '2020-10-07'],
  ['AZ3527011166620220612', '2022-09-24'],
  ['AZ3585911322920220721', '2022-09-19'],
  ['AZ3597511192820230604', '2023-08-05'],
  ['AZ3621411335320210621', '2021-07-09'],
  ['AZ3621511213620220717', '2022-09-24'],
  ['AZ3652211386520200510', '2020-06-04'],
  ['AZ3697411369720210713', '2021-07-24'],
  ['CA3298011643520210501', '2021-05-10'],
  ['CA3378011763820201203', '2020-12-19'],
  ['CA3388811668420200917', '2021-01-13'],
  ['CA3405311699120200905', '2021-01-03'],
  ['CA3437011712020250610', '2025-06-26'],
  ['CA3454311855920250122', '2025-02-21'],
  ['CA3478712005220240705', '2025-05-15'],
  ['CA3480311887820240615', '2024-08-05'],
  ['CA3644612168220200818', '2020-09-06'],
  ['CA3780512029420200820', '2020-12-02'],
  ['CA3792911898320200817', '2021-01-11'],
  ['CA3858612053820210815', '2023-07-30'],
  ['CA3862811985720210704', '2021-11-17'],
  ['CA4075212333720210731', '2023-04-27'],
  ['CA4076612364320240716', '2025-01-11'],
  ['CA4093612292720230815', '2023-11-03'],
  ['CA4106412076220200720', '2020-08-12'],
  ['CA4186812327820220730', '2023-07-01'],
  ['CO3727110823720200614', '2020-07-28'],
  ['CO3735610351820200518', '2020-05-18'],
  ['CO3805510340720200411', '2020-05-18'],
  ['CO3806410322020220412', '2022-04-25'],
  ['CO3909810904520230921', '2023-10-31'],
  ['CO3933610852620200731', '2020-09-16'],
  ['CO4015410538220201017', '2020-11-22'],
  ['CO4026410779020200707', '2020-09-01'],
  ['CO4042910524920240729', '2024-12-11'],
  ['CO4060910587920200813', '2021-10-18'],
  ['FL2902908143620250321', '2025-06-01'],
  ['FL2911508171720230301', '2023-05-28'],
  ['FL3020308494120230819', '2023-10-01'],
  ['FL3022308494320230819', '2023-12-07'],
  ['FLFirstPoint20260212', '2026-02-18'],
  ['ID4250111542220210804', '2021-08-11'],
  ['ID4250811510220240627', '2024-07-21'],
  ['ID4253711500720210703', '2021-07-17'],
  ['ID4262311348620240706', '2024-07-18'],
  ['ID4262711440320220906', '2022-09-10'],
  ['ID4265011508920260605', '2026-06-21'],
  ['ID4272011525420250528', '2025-06-06'],
  ['ID4292711637220240805', '2024-08-10'],
  ['ID4296011441220200731', '2020-08-11'],
  ['ID4348211420720241005', '2024-10-14'],
  ['ID4369611305520200702', '2020-07-27'],
  ['ID4384711554020260818', '2026-10-24'],
  ['ID4405111199720250711', '2025-07-18'],
  ['ID4420311640520220929', '2022-10-05'],
  ['ID4446811584420230816', '2023-10-30'],
  ['ID4645911452820210707', '2021-10-18'],
  ['ID4652511659420210811', '2021-11-07'],
  ['ID4654311496020220821', '2022-10-18'],
  ['ID4657211434720220822', '2022-10-18'],
  ['ID4663411659320240715', '2024-09-27'],
  ['KS3717009683020250314', '2025-03-14'],
  ['KS3782409694220230331', '2023-04-14'],
  ['KS3808009919320220329', '2022-04-02'],
  ['KS3836309683820221023', '2022-11-05'],
  ['KS3919209595820201118', '2020-11-30'],
  ['KS3945309669320240405', '2024-04-13'],
  ['KY3669108403420250322', '2025-03-24'],
  ['LA2991209334620210223', '2021-03-04'],
  ['LA3155309252220210325', '2021-04-08'],
  ['MD3835507594420220220', '2022-02-19'],
  ['MN4410609346020240303', '2024-03-29'],
  ['MN4770309629020200521', '2020-05-30'],
  ['MN4771209630220210329', '2022-04-27'],
  ['MO3681609315420231213', '2023-12-19'],
  ['MO3682109304620230403', '2023-05-01'],
  ['MO3784109086820240401', '2024-04-12'],
  ['MS3094508926720230222', '2023-03-08'],
  ['MS3100708898820250301', '2025-03-17'],
  ['MS3115708913820220130', '2022-02-06'],
  ['MS3115908914120210313', '2021-03-18'],
  ['MS3467708910920250322', '2025-06-05'],
  ['MT4504710573520200722', '2020-08-04'],
  ['MT4529310571720200614', '2020-07-08'],
  ['MT4536710657320211005', '2021-10-21'],
  ['MT4541710565520201006', '2020-10-31'],
  ['MT4555711165420200823', '2020-09-12'],
  ['MT4571210446620201012', '2020-11-02'],
  ['MT4583610597120200805', '2020-08-17'],
  ['MT4626310740220220804', '2022-09-11'],
  ['MT4729510460420210809', '2021-08-27'],
  ['MT4738010691520200902', '2020-10-09'],
  ['MT4745010963720210801', '2021-08-23'],
  ['MT4752211441520230730', '2023-09-15'],
  ['MT4781811450720220730', '2022-10-13'],
  ['MT4781811467020230730', '2023-09-15'],
  ['MT4802810997920231019', '2023-10-19'],
  ['MT4828411400920230730', '2023-10-20'],
  ['NC3544308340620220326', '2022-04-24'],
  ['NC3573708299820221123', '2022-12-12'],
  ['ND4640009746920210330', '2021-04-10'],
  ['ND4762110329720210403', '2021-09-28'],
  ['NE4176410250020250910', '2025-09-19'],
  ['NE4265910363820260609', '2026-08-05'],
  ['NE4278710359020240918', '2024-11-13'],
  ['NM3152910871320230703', '2023-07-30'],
  ['NM3212110384520200729', '2020-08-08'],
  ['NM3295710887520230910', '2023-09-18'],
  ['NM3331510856220200628', '2020-09-03'],
  ['NM3340210587120210426', '2021-07-12'],
  ['NM3340610828920230519', '2023-10-08'],
  ['NM3370310385020230908', '2023-09-22'],
  ['NM3371010845920230715', '2023-09-23'],
  ['NM3413410554320220520', '2022-07-02'],
  ['NM3468110528520230910', '2023-09-25'],
  ['NM3548110728720250808', '2025-10-02'],
  ['NM3583110586320200818', '2020-12-09'],
  ['NM3647710620720210529', '2021-10-05'],
  ['NV3599911559820210610', '2021-07-29'],
  ['NV3731011483320200719', '2020-08-13'],
  ['NV3736211460420200729', '2020-09-02'],
  ['NV3774011500120210309', '2021-03-21'],
  ['NV3833511422820200626', '2020-07-29'],
  ['NV3883311498820200624', '2020-07-12'],
  ['NV3884311963920200707', '2020-08-04'],
  ['NV4004311451520240707', '2024-08-15'],
  ['NV4131911680120241006', '2024-10-22'],
  ['NV4144211698920260726', '2026-08-15'],
  ['NV4182211957020240626', '2024-07-09'],
  ['NV4190111855220240707', '2024-07-24'],
  ['OK3439009738320220411', '2022-04-19'],
  ['OK3514009613220220303', '2022-03-25'],
  ['OK3517509594420241009', '2024-11-09'],
  ['OK3633809642220250311', '2025-04-08'],
  ['OK3638409634020210408', '2021-04-19'],
  ['OK3650209623320210402', '2021-04-19'],
  ['OK3652109665120240406', '2024-04-13'],
  ['OK3657109638620240315', '2024-04-13'],
  ['OK3662209644020250314', '2025-04-10'],
  ['OK3664409667320220401', '2022-05-09'],
  ['OK3664809603720220406', '2022-04-26'],
  ['OK3666109678620230329', '2023-04-14'],
  ['OK3675709614220220414', '2022-05-09'],
  ['OR4218612304720240620', '2024-11-07'],
  ['OR4242612068520230918', '2023-12-15'],
  ['OR4250212055220200721', '2020-10-01'],
  ['OR4275611811920200817', '2020-10-18'],
  ['OR4319711760920240725', '2024-10-07'],
  ['OR4326511740520240725', '2024-11-06'],
  ['OR4349211725020220908', '2022-10-03'],
  ['OR4365411826120210702', '2021-08-22'],
  ['OR4368511811420240724', '2024-09-20'],
  ['OR4372612216720220801', '2024-07-30'],
  ['OR4382011802720240724', '2024-09-22'],
  ['OR4386611749620220929', '2022-10-18'],
  ['OR4417212223120200908', '2021-09-29'],
  ['OR4478712099720230917', '2023-10-19'],
  ['OR4487811725520240805', '2024-12-01'],
  ['OR4534312237820200907', '2020-10-09'],
  ['OR4556212040420200429', '2020-05-22'],
  ['SD4389410235620240822', '2024-09-09'],
  ['SD4437910220020220809', '2022-08-31'],
  ['SD4501009798220241026', '2024-10-26'],
  ['TN3635508426320250312', '2025-03-26'],
  ['TX2693409815820220216', '2022-02-15'],
  ['TX2707409756020210320', '2021-03-27'],
  ['TX2870309854120220315', '2022-03-20'],
  ['TX2958409454720231210', '2023-12-19'],
  ['TX2966909410420221109', '2022-11-09'],
  ['TX2968709855320220409', '2022-04-14'],
  ['TX3015709825320220802', '2022-08-17'],
  ['TX3111910137620200901', '2020-09-04'],
  ['TX3138809836220220314', '2022-03-25'],
  ['TX3150909828320220518', '2022-05-29'],
  ['TX3181109922820220507', '2022-05-14'],
  ['TX3190109865020210920', '2021-09-26'],
  ['TX3194110484420210511', '2021-07-09'],
  ['TX3279609848020220929', '2022-10-06'],
  ['TX3287009947020200827', '2020-08-30'],
  ['TX3346910105320220401', '2022-04-07'],
  ['TX3444510022220211226', '2021-12-28'],
  ['TX3520910132520220406', '2022-04-07'],
  ['TX3543110068920220406', '2022-04-12'],
  ['TX3548810036120220401', '2022-04-07'],
  ['TX3553710125120200609', '2020-06-11'],
  ['TX3563110185120240227', '2024-04-04'],
  ['UT3765111380020210618', '2021-07-14'],
  ['UT3815511247920230804', '2023-09-29'],
  ['UT3867511318120200625', '2020-08-08'],
  ['UT3906410924620230710', '2023-08-02'],
  ['UT3932711339120200719', '2020-09-12'],
  ['UT4020111189120200628', '2020-08-05'],
  ['UT4102211143920201017', '2020-10-29'],
  ['UT4110311287120240731', '2024-07-28'],
  ['UT4159411137320240806', '2024-09-23'],
  ['VA3847707834720231026', '2023-12-14'],
  ['WA4616211989620220705', '2022-07-26'],
  ['WA4645412016020240615', '2024-06-25'],
  ['WA4656911827120240703', '2024-08-16'],
  ['WA4659411840820260808', '2026-08-23'],
  ['WA4772812134620220910', '2023-09-14'],
  ['WA4791211798620210721', '2021-11-10'],
  ['WA4811711895920260716', '2026-11-04'],
  ['WA4813711903820200723', '2020-09-11'],
  ['WA4832212135520220825', '2023-09-22'],
  ['WA4836011949320200907', '2020-10-31'],
  ['WA4872212113620230729', '2023-11-28'],
  ['WY4121710492020240301', '2024-06-29'],
  ['WY4276510568720240821', '2024-09-22'],
  ['WY4362210809620240909', '2024-10-15'],
  ['WY4430110429420220731', '2022-10-18'],
  ['WY4438510646620220821', '2022-08-27'],
  ['WY4453610548720240821', '2024-11-01'],
  ['WY4493610576720240901', '2024-11-01'],
  ['WY4495510561720240911', '2024-11-11']
];

var PERIM_ASSET = 'USFS/GTAC/MTBS/burned_area_boundaries/v1';   // or your own fire asset
var PERIM_ID = 'Event_ID';        // ID column in PERIM_ASSET (file ids are matched by prefix)
var NAME_COL = 'Incid_Name', ACRES_COL = 'BurnBndAc';
var DRIVE_FOLDER = 'fire_s2_chips';

var USE_ANNUAL_NLCD = true;       // false = NLCD 2021 release for every fire
var MIN_T0_DAYS = 3;             // t0 must be at least this many days after ignition (some
                                 // test "t0" images are from before or on the ignition day)
var MAX_T0_DAYS = 120;           // only pick fires whose t0 image is <= this many days after
                                 // ignition (some test t0 images are a year or more later)
var PICK_BY = 'contrast';         // 'contrast': per class, the fire whose burn stands out most at
                                  // t0 (largest NBR drop, unburned ring minus burned area);
                                  // 'share': the fire where the class covers the most
var MIN_SHARE = 0.5;              // with 'contrast', the class must cover >= this share
var EXCLUDE_IDS = ['AZ3268811247420230622',   // Goldwater: burn barely visible at t0
                   'TX2693409815820220216'];  // 755: "t0" image is from before ignition
var N_WETLAND = 3;                // extra wetland fires (woody or emergent herbaceous wetland)
var WETLAND_CLASSES = [90, 95];

var PINE_ID = 'CO3933610852620200731';
var PINE_POST = '2020-09-16';
var FP_ID = 'FLFirstPoint20260212';
var FP_LON = -80.8683, FP_LAT = 27.0969;   // First Point, NIFC incident point
var FP_PRE = '2026-02-08', FP_POST = '2026-02-18';
var FP_DNBR = 0.1;                // First Point burned threshold (marsh fires give low dNBR)
var FP_CLASS = 95;                // NLCD emergent herbaceous wetland (lake-bed marsh)

// NLCD classes to draw from (12 perennial ice/snow left out)
var CLASSES = {11: 'Open water', 21: 'Developed, open space', 22: 'Developed, low',
               23: 'Developed, medium', 24: 'Developed, high', 31: 'Barren',
               41: 'Deciduous forest', 42: 'Evergreen forest', 43: 'Mixed forest',
               52: 'Shrub/scrub', 71: 'Grassland/herbaceous', 81: 'Pasture/hay',
               82: 'Cultivated crops', 90: 'Woody wetlands', 95: 'Emergent herbaceous wetlands'};

var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12'];
var BAD_SCL = [0, 1, 3, 8, 9, 10, 11];
var S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED');   // same collection as the exports

// ---- land cover ----
var NLCD_ANNUAL = ee.ImageCollection('projects/sat-io/open-datasets/USGS/ANNUAL_NLCD/LANDCOVER');
var NLCD_2021 = ee.Image(ee.ImageCollection('USGS/NLCD_RELEASES/2021_REL/NLCD')
  .filter(ee.Filter.eq('system:index', '2021')).first()).select('landcover');
if (USE_ANNUAL_NLCD) {
  print('Annual NLCD years available:', NLCD_ANNUAL.aggregate_array('system:time_start')
    .map(function (t) { return ee.Date(t).get('year'); }));
}
function landcover(day) {                // latest map from before the fire (t0) year
  if (!USE_ANNUAL_NLCD) return NLCD_2021.rename('lc');
  var y0 = ee.Date.fromYMD(ee.Date(day).get('year'), 1, 1);
  var before = NLCD_ANNUAL.filterDate('1985-01-01', y0).sort('system:time_start', false);
  var latest = NLCD_ANNUAL.sort('system:time_start', false);
  return ee.Image(ee.Algorithms.If(before.size().gt(0), before.first(), latest.first()))
    .select(0).rename('lc');
}

// ---- 1. test fires -> perimeters ----
if (TEST_FIRES.length === 0) {
  throw new Error('Paste the TEST_FIRES block from test_fires_for_gee.js first.');
}
var perims = ee.FeatureCollection(PERIM_ASSET);
var tests = ee.FeatureCollection(TEST_FIRES
  .filter(function (r) { return r[0] !== FP_ID && r[0].indexOf(PINE_ID.slice(0, 18)) !== 0; })
  .map(function (r) { return ee.Feature(null, {tid: r[0], post_day: r[1]}); }));

function attachPerimeter(t) {
  var tid = ee.String(t.get('tid'));
  var hit = perims.filter(ee.Filter.stringStartsWith(PERIM_ID, tid));
  return ee.Feature(ee.Algorithms.If(hit.size().gt(0),
    ee.Feature(hit.first()).set({Event_ID: tid, post_day: t.get('post_day'), matched: 1}),
    t.set({Event_ID: tid, matched: 0})));
}
var matched = tests.map(attachPerimeter);
print('Test fires pasted:', tests.size(), 'matched to a perimeter:',
      matched.filter(ee.Filter.eq('matched', 1)).size());
print('Not matched (first 20):', matched.filter(ee.Filter.eq('matched', 0))
      .limit(20).aggregate_array('Event_ID'));
matched = matched.filter(ee.Filter.eq('matched', 1)).map(function (f) {
  var ig = ee.Date.parse('YYYYMMdd', ee.String(f.get('Event_ID')).slice(-8));
  return f.set('t0_days', ee.Date(f.get('post_day')).difference(ig, 'day'));
});
print('Matched fires with t0 more than ' + MAX_T0_DAYS + ' days after ignition (not picked):',
      matched.filter(ee.Filter.gt('t0_days', MAX_T0_DAYS)).size());
print('Matched fires with t0 less than ' + MIN_T0_DAYS + ' days after ignition (not picked):',
      matched.filter(ee.Filter.lt('t0_days', MIN_T0_DAYS)).aggregate_array('Event_ID'));
matched = matched.filter(ee.Filter.lte('t0_days', MAX_T0_DAYS))
                 .filter(ee.Filter.gte('t0_days', MIN_T0_DAYS));

function labelClass(f) {
  var lc = landcover(f.get('post_day'));
  var hist = ee.Dictionary(lc.reduceRegion({
    reducer: ee.Reducer.frequencyHistogram(), geometry: f.geometry(), scale: 30,
    maxPixels: 1e9, bestEffort: true, tileScale: 4}).get('lc'));
  var vals = hist.values();
  var has = vals.size().gt(0);
  var maxv = ee.Number(ee.Algorithms.If(has, vals.reduce(ee.Reducer.max()), 0));
  var total = ee.Number(ee.Algorithms.If(has, vals.reduce(ee.Reducer.sum()), 1));
  var cls = ee.Algorithms.If(has, ee.Number.parse(hist.keys().get(vals.indexOf(maxv))), -1);
  return f.set({lc_class: cls, lc_frac: maxv.divide(total)});
}
var labelled = matched.map(labelClass);
print('Test fires per dominant NLCD class:', labelled.aggregate_histogram('lc_class'));

// ---- 2. picks ----
labelled = labelled.filter(ee.Filter.inList('Event_ID', EXCLUDE_IDS).not());

// how visible the burn is at t0: mean NBR of the unburned ring minus mean NBR inside the
// perimeter (same land-cover class only). Large = clear burn scar; near 0 = hard to see.
function addContrast(f) {
  var geom = f.geometry(), day = ee.String(f.get('post_day'));
  var nbr = image(day, geom.buffer(2500)).normalizedDifference(['B8A', 'B12']);
  var same = landcover(day).eq(ee.Number(f.get('lc_class')));
  var inner = geom.buffer(-60, 10);
  var ring = geom.buffer(2000, 10).difference(geom.buffer(500, 10), 10);
  var mean = function (g) {
    return nbr.updateMask(same).reduceRegion({reducer: ee.Reducer.mean(), geometry: g,
      scale: 30, maxPixels: 1e9, bestEffort: true, tileScale: 4}).get('nd'); };
  var a = mean(inner), b = mean(ring);
  return f.set('nbr_contrast', ee.Algorithms.If(ee.Algorithms.IsEqual(a, null), null,
    ee.Algorithms.If(ee.Algorithms.IsEqual(b, null), null, ee.Number(b).subtract(a))));
}
var pool = labelled;
var sortKey = 'lc_frac';
if (PICK_BY === 'contrast') {
  pool = labelled.filter(ee.Filter.gte('lc_frac', MIN_SHARE)).map(addContrast)
    .filter(ee.Filter.notNull(['nbr_contrast']));
  sortKey = 'nbr_contrast';
}
var picks = ee.FeatureCollection([]);
Object.keys(CLASSES).forEach(function (k) {
  picks = picks.merge(pool.filter(ee.Filter.eq('lc_class', Number(k)))
    .sort(sortKey, false).limit(1).map(function (f) { return f.set('pick', 'class'); }));
});
var wetland = pool.filter(ee.Filter.inList('lc_class', WETLAND_CLASSES))
  .filter(ee.Filter.inList('Event_ID', picks.aggregate_array('Event_ID')).not())
  .sort(sortKey, false).limit(N_WETLAND)
  .map(function (f) { return f.set('pick', 'wetland'); });

var pine = labelClass(ee.Feature(perims.filter(ee.Filter.stringStartsWith(PERIM_ID, PINE_ID)).first())
  .set({Event_ID: PINE_ID, pick: 'Pine Gulch', post_day: PINE_POST}));
var firstPoint = ee.Feature(ee.Geometry.Point([FP_LON, FP_LAT]).buffer(6000), {
  Event_ID: FP_ID, pick: 'First Point', post_day: FP_POST,
  lc_class: FP_CLASS}).set(NAME_COL, 'FIRST POINT');

var fires = picks.merge(wetland).merge(ee.FeatureCollection([pine, firstPoint]));
print('Fires to sample (check names, classes, shares):',
      fires.select(['Event_ID', NAME_COL, 'pick', 'lc_class', 'lc_frac', 'nbr_contrast', 'post_day'],
                   null, false));
Map.addLayer(fires, {color: 'red'}, 'selected fires');

// ---- 3. spectra ----
function image(day, geom) {
  var d = ee.Date(day);
  var m = S2.filterBounds(geom).filterDate(d, d.advance(1, 'day')).mosaic();
  var ok = m.select('SCL').remap(BAD_SCL, BAD_SCL.map(function () { return 0; }), 1).eq(1);
  return m.select(BANDS).divide(10000).updateMask(ok);
}
function sclWater(day, geom) {   // SCL class 6 = water, on that date
  var d = ee.Date(day);
  return S2.filterBounds(geom).filterDate(d, d.advance(1, 'day')).mosaic().select('SCL').eq(6);
}

var red = ee.Reducer.mean().combine(ee.Reducer.stdDev(), null, true)
  .combine(ee.Reducer.count(), null, true);

var rows = fires.map(function (f) {
  f = ee.Feature(f);
  var isFP = ee.String(f.get('Event_ID')).equals(FP_ID);
  var postDay = ee.String(f.get('post_day'));
  var geom = f.geometry();
  var pre = image(FP_PRE, geom.buffer(2500));   // used only for First Point's dNBR mask
  var post = image(postDay, geom.buffer(2500));

  var nbr = function (i) { return i.normalizedDifference(['B8A', 'B12']); };
  var dnbr = nbr(pre).subtract(nbr(post));
  var water = sclWater(FP_PRE, geom.buffer(2500)).or(sclWater(postDay, geom.buffer(2500)));
  var fpBurn = dnbr.gt(FP_DNBR).and(water.not()).clip(geom);
  var fpCtrl = dnbr.abs().lt(0.05).and(water.not()).clip(geom);

  var cls = ee.Number(f.get('lc_class'));
  var sameClass = landcover(postDay).eq(cls);
  var inner = geom.buffer(-60, 10);
  var ring = geom.buffer(2000, 10).difference(geom.buffer(500, 10), 10);
  var burnMask = ee.Image(ee.Algorithms.If(isFP, fpBurn, ee.Image(0).paint(inner, 1).and(sameClass)));
  var ctrlMask = ee.Image(ee.Algorithms.If(isFP, fpCtrl, ee.Image(0).paint(ring, 1).and(sameClass)));
  var region = ee.Algorithms.If(isFP, geom, geom.buffer(2000, 10));

  function stats(img, mask, imgName, zone, day) {
    var s = img.updateMask(mask).reduceRegion({reducer: red, geometry: region,
      scale: 20, maxPixels: 1e10, bestEffort: true, tileScale: 4});
    return ee.Feature(null, s).set({
      Event_ID: f.get('Event_ID'), name: f.get(NAME_COL), pick: f.get('pick'),
      lc_class: cls, lc_frac: f.get('lc_frac'), acres: f.get(ACRES_COL),
      image: imgName, zone: zone, date: day,
      zone_method: ee.Algorithms.If(isFP,
        zone === 'burned' ? 'dNBR > ' + FP_DNBR + ', SCL water removed (no perimeter)'
                          : '|dNBR| < 0.05, SCL water removed (no perimeter)',
        zone === 'burned' ? 'perimeter, 60 m inset, same NLCD class'
                          : '500-2000 m ring outside perimeter, same NLCD class')});
  }
  return ee.FeatureCollection([stats(post, burnMask, 'post', 'burned', postDay),
                               stats(post, ctrlMask, 'post', 'control', postDay)]);
}).flatten();

var cols = ['Event_ID', 'name', 'pick', 'lc_class', 'lc_frac', 'acres', 'image', 'zone',
            'zone_method', 'date'];
BANDS.forEach(function (b) { cols.push(b + '_mean', b + '_stdDev'); });
cols.push('B2_count');
Export.table.toDrive({collection: rows, description: 'fire_spectral_curves_nlcd',
                      folder: DRIVE_FOLDER, fileFormat: 'CSV', selectors: cols});
print('Start "fire_spectral_curves_nlcd" in the Tasks tab.');

// ---- which Sentinel-2 scenes were used: one row per fire x scene (tile) on the t0 date ----
var scenes = fires.map(function (f) {
  f = ee.Feature(f);
  var d = ee.Date(f.get('post_day'));
  var col = S2.filterBounds(f.geometry()).filterDate(d, d.advance(1, 'day'));
  return ee.FeatureCollection(col.map(function (i) {
    return ee.Feature(null, {Event_ID: f.get('Event_ID'), name: f.get(NAME_COL),
      date: f.get('post_day'), PRODUCT_ID: i.get('PRODUCT_ID'), tile: i.get('MGRS_TILE'),
      gee_id: i.get('system:index')});
  }));
}).flatten();
Export.table.toDrive({collection: scenes, description: 'fire_spectral_scenes',
  folder: DRIVE_FOLDER, fileFormat: 'CSV',
  selectors: ['Event_ID', 'name', 'date', 'PRODUCT_ID', 'tile', 'gee_id']});
print('Also start "fire_spectral_scenes" for the Sentinel-2 product IDs behind each curve.');