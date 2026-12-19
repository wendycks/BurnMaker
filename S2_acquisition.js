/**
 * ASPRS 2026 GeoChallenge - BurnMaker
 * Module: Sentinel-2 Image Acquisition
 * Platform: Google Earth Engine (JavaScript Code Editor)
 *
 * Purpose:
 *  Select cloud-screened Sentinel-2 L2A acquisitions around wildfire events and
 *  export co-registered image chips with a burned/unburned label, for training and
 *  evaluating burned-area segmentation models.
 *
 * Method:
 *  For each fire polygon, an end date is taken from the first non-empty column in
 *  FireOutDat, ControlDat, Containmen. The acquisition closest to each target date
 *  is then chosen within a search window:
 *    - pre: just before ignition (ig_date), up to 60 days before <--Not relevant to work done
 *    - t0:  fire end date (7 days before to 14 days after)
 *    - t30: fire end date + 30 days (+/- 14 days) <--Not relevant to work done
 *    - t90: fire end date + 90 days (+/- 21 days) <--Not relevant to work done
 *  Tiles with CLOUDY_PIXEL_PERCENTAGE >= 80 are skipped first. A date then qualifies
 *  only if the 5 km buffered bounding box has at least 95% data coverage and at least
 *  80% clear pixels according to the SCL band (SCL 0, 1, 3, 8, 9, 10, 11 = not clear).
 *  Same-day tiles are mosaicked. Imagery: COPERNICUS/S2_SR_HARMONIZED, which removes
 *  the January 2022 reflectance offset so all years share one scale.
 *  (Our models were trained on the t0 images only; pre was kept for context figures,
 *  and t30/t90 were not used.)
 *
 * Inputs:
 *  Fire perimeter FeatureCollection with event_id, ig_date, and at least one end-date
 *  column (FireOutDat, ControlDat, Containmen). Upload your own as an asset and set
 *  FIRES below.
 *
 * Outputs:
 *  STAGE 1: asset and CSV of the selected dates and quality statistics per fire.
 *  STAGE 2: GeoTIFF chips (10 m, native UTM zone) with bands B2-B8A, B11, B12, SCL,
 *           and a binary label band (1 = burned, 0 = unburned), exported to Google
 *           Drive. File names: <event_id>_<pre|t0|t30|t90>_<YYYY-MM-DD>.tif
 *
 * How to run:
 *  1. Replace YOUR_PROJECT and YOUR_FIRE_PERIMETERS with your own Earth Engine
 *     project and fire perimeter asset.
 *  2. Run with STAGE = 1. In the Tasks tab, start the asset and CSV exports.
 *  3. When the selection asset finishes, set STAGE = 2 and run again. Start the image
 *     export tasks (N_EXPORT fires at a time; GEE slows down past ~100 tasks).
 */

// CONFIG
var STAGE = 1; // 1 = choose dates and export table; 2 = export image chips

// Fire polygons (should be a GEE asset)
var FIRES = ee.FeatureCollection('projects/YOUR_PROJECT/assets/YOUR_FIRE_PERIMETERS');
var ID_COL = 'event_id';
var IG_COL = 'ig_date';

// End-date columns in priority order --> the first non-empty one is used for each fire
// A column name that doesn't exist is skipped
var END_COLS = ['FireOutDat', 'ControlDat', 'Containmen'];

var BUFFER_M = 5000; // buffer around each fire polygon (m)
var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12', 'SCL'];

// SCL classes that count as "not clear": 0 no data, 1 saturated/defective,
// 3 cloud shadow, 8 cloud medium, 9 cloud high, 10 cirrus, 11 snow/ice
// Remove 11 if winter snow keeps rejecting every t90 image at high-elevation fires
var BAD_SCL = [0, 1, 3, 8, 9, 10, 11];

var MIN_COVER = 0.95; // fraction of box that must have data on the chosen date
var MIN_CLEAR = 0.80; // fraction of covered pixels that must be clear per SCL definition
var STAT_SCALE = 100; 
var EXPORT_SCALE = 10; // export pixel size (m) --> 20 = native SWIR/red-edge (since we're exporting these bands)

// Search windows around each target
// t0: up to 7 days before and 14 after the end date (images before containment may
// still show active fire or smoke) --> tweak if needed
var TIMEPOINTS = [
//  {name: 'pre', ref: 'ig',  offset: -1, before: 60, after: 0},
  {name: 't0',  ref: 'end', offset: 0,  before: 7,  after: 14},
//  {name: 't30', ref: 'end', offset: 30, before: 14, after: 14},
//  {name: 't90', ref: 'end', offset: 90, before: 21, after: 21}
];

var TEST_LIMIT = null; // STAGE 1: null = all
var N_EXPORT = 2; // STAGE 2: number of fires to export (each should make up to 4 tasks (e.g., pre, t0, t30, and/or t90)

var SELECTION_ASSET = 'projects/YOUR_PROJECT/assets/fire_s2_selection';
var DRIVE_FOLDER = 'fire_s2_chips';

// Tile-level prefilter --> the real cloud check uses SCL in the box
var S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80));

// HELPERS 

// True if a property is null or an empty string
function isMissing(v) {
  return ee.Algorithms.If(
    ee.Algorithms.IsEqual(v, null), true,
    ee.Algorithms.If(
      ee.String(ee.Algorithms.ObjectType(v)).equals('String'),
      ee.String(v).trim().length().eq(0),
      false));
}

// Convert a date property to ee.Date
function toDate(v) {
  var t = ee.String(ee.Algorithms.ObjectType(v));
  return ee.Date(ee.Algorithms.If(
    t.equals('String'),
    ee.String(v).replace('/', '-', 'g').slice(0, 10),
    v));
}

// First non-empty end-date column, as {ms, src}. ms = -1 if none found
function endInfo(f) {
  var acc = ee.Dictionary({ms: -1, src: 'none'});
  END_COLS.slice().reverse().forEach(function (col) {
    var v = f.get(col);
    acc = ee.Dictionary(ee.Algorithms.If(
      isMissing(v), acc,
      ee.Dictionary({ms: toDate(v).millis(), src: col})));
  });
  return acc;
}

function fireBox(f) {
  return ee.Feature(f).geometry().buffer(BUFFER_M, 100).bounds(100);
}

// Among acquisition dates in the window, return the one closest to target that passes
// the cover and clear thresholds inside the box (Same-day tiles are mosaicked)
function pickBest(box, target, before, after) {
  var col = S2.filterBounds(box)
    .filterDate(target.advance(-before, 'day'), target.advance(after + 1, 'day'))
    .map(function (img) { return img.set('day', img.date().format('YYYY-MM-dd')); });

  var days = ee.List(col.aggregate_array('day')).distinct();

  var zeros = BAD_SCL.map(function () { return 0; });
  var cands = ee.FeatureCollection(days.map(function (d) {
    var day = ee.Date.parse('YYYY-MM-dd', d);
    var scl = col.filter(ee.Filter.eq('day', d)).select('SCL').mosaic();
    var cover = scl.gt(0).unmask(0).rename('cover'); // 1 where data exists
    var clear = scl.remap(BAD_SCL, zeros, 1).rename('clear'); // masked where no data
    var s = cover.addBands(clear).reduceRegion({
      reducer: ee.Reducer.mean(), geometry: box, scale: STAT_SCALE,
      maxPixels: 1e10, bestEffort: true, tileScale: 4
    });
    return ee.Feature(null, {
      day: d,
      diff: day.difference(target, 'day').abs(),
      cover: s.get('cover'),
      clear: s.get('clear')
    });
  }));

  var good = cands
    .filter(ee.Filter.gte('cover', MIN_COVER))
    .filter(ee.Filter.gte('clear', MIN_CLEAR))
    .sort('diff');

  return ee.Feature(ee.Algorithms.If(
    good.size().gt(0), good.first(),
    ee.Feature(null, {day: 'none', diff: -1, cover: -1, clear: -1})));
}

function safeName(s) {
  return String(s).replace(/[^A-Za-z0-9_-]/g, '_').slice(0, 100);
}

//  STAGE 1 
if (STAGE === 1) {
  // Look at one of the records to check column names and date formats
  print('Example fire record (check date formats):', FIRES.first());

  var fires = TEST_LIMIT ? FIRES.limit(TEST_LIMIT) : FIRES;

  fires = fires.map(function (f) {
    var e = endInfo(f);
    var lon = ee.Number(f.geometry().centroid(100).coordinates().get(0));
    var zone = lon.add(180).divide(6).floor().add(1);
    return f.set({
      end_ms: e.get('ms'),
      end_src: e.get('src'),
      end_date: ee.Algorithms.If(ee.Number(e.get('ms')).gt(0),
        ee.Date(e.get('ms')).format('YYYY-MM-dd'), 'none'),
      ig_ms: ee.Algorithms.If(isMissing(f.get(IG_COL)), -1, toDate(f.get(IG_COL)).millis()),
      utm_crs: ee.String('EPSG:').cat(ee.Number(32600).add(zone).format('%d'))
    });
  });

  var skipped = fires.filter(ee.Filter.or(
    ee.Filter.lte('end_ms', 0), ee.Filter.lte('ig_ms', 0)));
  print('Fires skipped (no usable end date or ig_date):', skipped.size());

  fires = fires.filter(ee.Filter.gt('end_ms', 0)).filter(ee.Filter.gt('ig_ms', 0));

  var selected = fires.map(function (f) {
    var box = fireBox(f);
    var props = {};
    TIMEPOINTS.forEach(function (tp) {
      var refMs = tp.ref === 'ig' ? f.get('ig_ms') : f.get('end_ms');
      var target = ee.Date(refMs).advance(tp.offset, 'day');
      var best = pickBest(box, target, tp.before, tp.after);
      props[tp.name + '_target'] = target.format('YYYY-MM-dd');
      props[tp.name + '_date'] = best.get('day');
      props[tp.name + '_diff'] = best.get('diff');
      props[tp.name + '_cover'] = best.get('cover');
      props[tp.name + '_clear'] = best.get('clear');
    });
    return f.set(props);
  });

  // /look at the first result
  print('First selection result:', selected.first());
  Map.centerObject(fires.first(), 10);
  Map.addLayer(fires, {color: 'red'}, 'fires');
  Map.addLayer(fires.map(function (f) { return ee.Feature(fireBox(f)); }),
    {color: 'yellow'}, 'export boxes', false);

  // Columns for the CSV
  var cols = [ID_COL, IG_COL, 'end_date', 'end_src', 'utm_crs'];
  TIMEPOINTS.forEach(function (tp) {
    ['_target', '_date', '_diff', '_cover', '_clear'].forEach(function (s) {
      cols.push(tp.name + s);
    });
  });

  // Asset keeps the fire geometry (needed for STAGE 2)--> CSV is for review
  Export.table.toAsset({
    collection: selected, description: 'fire_s2_selection_asset', assetId: SELECTION_ASSET
  });
  Export.table.toDrive({
    collection: selected, description: 'fire_s2_selection_csv',
    folder: DRIVE_FOLDER, fileFormat: 'CSV', selectors: cols
  });
}

// STAGE 2 
if (STAGE === 2) {
  var sel = ee.FeatureCollection(SELECTION_ASSET);
  var subset = N_EXPORT ? sel.limit(N_EXPORT) : sel;

  var propNames = [ID_COL, 'utm_crs'];
  TIMEPOINTS.forEach(function (tp) { propNames.push(tp.name + '_date'); });

  // Small client-side list of IDs and dates
  var rows = subset.select(propNames, null, false).getInfo().features;

  rows.forEach(function (row) {
    var p = row.properties;
    var fire = ee.Feature(sel.filter(ee.Filter.eq(ID_COL, p[ID_COL])).first());
    var box = fireBox(fire);

    // Label band --> 1 inside the fire polygon, 0 elsewhere in the box
    var label = ee.Image(0).paint(ee.FeatureCollection([fire]), 1).rename('label');

    TIMEPOINTS.forEach(function (tp) {
      var d = p[tp.name + '_date'];
      if (!d || d === 'none') return;
      var day = ee.Date(d);
      var img = S2.filterBounds(box)
        .filterDate(day, day.advance(1, 'day'))
        .mosaic()
        .select(BANDS)
        .addBands(label)
        .toUint16();

      Export.image.toDrive({
        image: img,
        description: safeName(p[ID_COL] + '_' + tp.name + '_' + d),
        folder: DRIVE_FOLDER,
        region: box,
        scale: EXPORT_SCALE,
        crs: p.utm_crs, // native UTM zone of the fire
        maxPixels: 1e13,
        fileFormat: 'GeoTIFF'
      });
    });
  });
  print('Export tasks created for');
}
