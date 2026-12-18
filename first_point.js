/**
 * ASPRS 2026 GeoChallenge - BurnMaker
 * Module: Sentinel-2 Image Acquisition, case study without a perimeter (First Point Fire)
 * Platform: Google Earth Engine (JavaScript Code Editor)
 *
 * Purpose:
 *  Export Sentinel-2 L2A imagery for a recent fire that has no mapped perimeter yet,
 *  so the trained models can be applied to it. Our example is the First Point Fire
 *  (Okeechobee/Glades counties, Florida, February 2026), a wetland fire not covered
 *  by MTBS.
 *
 * Method:
 *  With no perimeter, the export area is a square box (10 km half-width) around the
 *  NIFC incident point. Within each search window, every Sentinel-2 date is screened:
 *  tiles with CLOUDY_PIXEL_PERCENTAGE >= 80 are skipped first, and a date then
 *  qualifies only if the box has at least 95% data coverage and at least 80% clear
 *  pixels according to the SCL band (SCL 0, 1, 3, 8, 9, 10, 11 = not clear).
 *  Same-day tiles are mosaicked. Imagery: COPERNICUS/S2_SR_HARMONIZED.
 *    - pre: latest clear image from 2026-01-01 to 2026-02-11 (day before discovery) <--Not relevant to work done
 *    - t0:  earliest clear image from 2026-02-14 to 2026-03-15 (after containment)
 *    - t30: clear image closest to 2026-03-15 (+/- 14 days) <--Not relevant to work done
 *  Dates come from NIFC and incident reports: discovered 2026-02-12, 100% contained
 *  2026-02-13. (Our models use the t0 image only; pre and t30 are for context.)
 *
 * Inputs:
 *  None besides the CONFIG values: incident point (LON, LAT), fire ID, UTM zone and
 *  search windows. To use another fire, change those values.
 *
 * Outputs:
 *  GeoTIFFs (10 m, UTM 17N) exported to Google Drive, one per time point, named
 *  <fire id>_<pre|t0|t30>_<YYYY-MM-DD>.tif, with bands B2-B8A, B11, B12, SCL and a
 *  label band. The label band is all 0 (a placeholder, since there is no reference
 *  perimeter); it keeps the same 12-band layout as the training chips so the files
 *  run through the same preprocessing and prediction scripts unchanged.
 *
 * How to run:
 *  1. Set LON/LAT, FIRE_ID, CRS (UTM zone) and the TIMEPOINTS windows for your fire.
 *  2. Run once. The Console lists every candidate date with its coverage and clear
 *     fraction; the map shows the box, the incident point, the chosen images and a
 *     dNBR preview, so you can check the burn scar falls inside the box.
 *  3. Start the export tasks in the Tasks tab.
 */

// ---- CONFIG ----
var LON = -80.88;   // NIFC incident point (longitude)
var LAT = 27.12;    // NIFC incident point (latitude)
var FIRE_ID = 'FLFirstPoint20260212';   // file prefix: <id>_<timepoint>_<date>.tif
var BUFFER_M = 10000;                   // half-width of the square box (m)
var EXPORT_SCALE = 10;                  // match your other exports (10 m)
var CRS = 'EPSG:32617';                 // UTM 17N (Lake Okeechobee)
var DRIVE_FOLDER = 'fire_s2_chips';
var BANDS = ['B2', 'B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B8A', 'B11', 'B12', 'SCL'];
var BAD_SCL = [0, 1, 3, 8, 9, 10, 11];
var MIN_COVER = 0.95;
var MIN_CLEAR = 0.80;

// Search windows: start, end (exclusive), and which end to prefer
var TIMEPOINTS = [
//  {name: 'pre', start: '2026-01-01', end: '2026-02-12', prefer: 'latest'},
  {name: 't0',  start: '2026-02-14', end: '2026-03-16', prefer: 'earliest'},
//  {name: 't30', start: '2026-03-01', end: '2026-03-30', prefer: 'closest', target: '2026-03-15'}
];

// ---- SETUP ----
var point = ee.Geometry.Point([LON, LAT]);
var box = point.buffer(BUFFER_M).bounds();
var S2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(box)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80))
  .map(function (img) { return img.set('day', img.date().format('YYYY-MM-dd')); });

function candidates(tp) {
  var col = S2.filterDate(tp.start, tp.end);
  var days = ee.List(col.aggregate_array('day')).distinct();
  var zeros = BAD_SCL.map(function () { return 0; });
  var ref = ee.Date(tp.target || tp.start);
  return ee.FeatureCollection(days.map(function (d) {
    var scl = col.filter(ee.Filter.eq('day', d)).select('SCL').mosaic();
    var s = scl.gt(0).unmask(0).rename('cover')
      .addBands(scl.remap(BAD_SCL, zeros, 1).rename('clear'))
      .reduceRegion({reducer: ee.Reducer.mean(), geometry: box, scale: 60,
                     maxPixels: 1e10, bestEffort: true});
    var date = ee.Date.parse('YYYY-MM-dd', d);
    return ee.Feature(null, {day: d, cover: s.get('cover'), clear: s.get('clear'),
                             days_from_ref: date.difference(ref, 'day').abs(),
                             millis: date.millis()});
  }));
}

function mosaicFor(day) {
  var d = ee.Date(day);
  return S2.filterDate(d, d.advance(1, 'day')).mosaic().select(BANDS);
}

var label = ee.Image(0).rename('label');   // placeholder: no perimeter yet

Map.centerObject(box, 11);
Map.addLayer(box, {color: 'yellow'}, 'export box');
Map.addLayer(point, {color: 'red'}, 'NIFC incident point');

var chosen = {};
TIMEPOINTS.forEach(function (tp) {
  var c = candidates(tp);
  print(tp.name + ' candidates (' + tp.start + ' to ' + tp.end + ')',
        c.sort('day').select(['day', 'cover', 'clear']));
  var good = c.filter(ee.Filter.gte('cover', MIN_COVER)).filter(ee.Filter.gte('clear', MIN_CLEAR));
  var sorted = tp.prefer === 'latest' ? good.sort('millis', false)
             : tp.prefer === 'earliest' ? good.sort('millis')
             : good.sort('days_from_ref');

  ee.Algorithms.If(good.size().gt(0), sorted.first().get('day'), 'none').evaluate(function (day) {
    if (day === 'none') {
      print('No clear ' + tp.name + ' image: loosen MIN_CLEAR or widen the window.');
      return;
    }
    print(tp.name + ' chosen: ' + day);
    chosen[tp.name] = day;
    var img = mosaicFor(day);
    Map.addLayer(img, {bands: ['B12', 'B8A', 'B4'], min: 0, max: 3500},
                 tp.name + ' ' + day + ' (false color)', tp.name !== 'pre');

    Export.image.toDrive({
      image: img.addBands(label).toUint16(),
      description: FIRE_ID + '_' + tp.name + '_' + day,
      folder: DRIVE_FOLDER, region: box, scale: EXPORT_SCALE, crs: CRS,
      maxPixels: 1e13, fileFormat: 'GeoTIFF'
    });

    // dNBR preview once both pre and t0 are known (for checking the box, NOT a label)
    if (chosen.pre && chosen.t0) {
      var nbr = function (i) { return i.normalizedDifference(['B8A', 'B12']); };
      var dnbr = nbr(mosaicFor(chosen.pre)).subtract(nbr(mosaicFor(chosen.t0)));
      Map.addLayer(dnbr, {min: -0.1, max: 0.6, palette: ['1a9850', 'ffffbf', 'd73027']},
                   'dNBR preview (pre ' + chosen.pre + ', t0 ' + chosen.t0 + ')');
    }
  });
});