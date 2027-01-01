import React, { useEffect, useMemo, useRef, useState } from 'react'
import { crosses } from './crossing.mjs'
import { fmt, Range, Result } from './LabControls.jsx'

const clamp = (x, min, max) => Math.max(min, Math.min(max, x))
const count = (n) => n.toLocaleString('en-US')
const total = (a) => a.reduce((sum, x) => sum + x, 0)
const missing = [13, 23, 39]
const orange = [255, 161, 76]
const teal = [58, 221, 196]
const grey = (v) => {
  const light = (255 * v) / 220
  return [light, light, light]
}

function gradient(
  low,
  high,
  stops = [
    [53, 23, 108],
    [32, 85, 161],
    [10, 173, 169],
    [239, 244, 109],
  ],
) {
  return (value) => {
    const f = clamp((value - low) / (high - low || 1), 0, 1) * (stops.length - 1)
    const a = Math.min(Math.floor(f), stops.length - 2)
    return stops[a].map((v, i) => v + (stops[a + 1][i] - v) * (f - a))
  }
}

function Raster({ title, shape, pixels, paint, point, select, flag, caption }) {
  const [h, w] = shape
  const ref = useRef()
  useEffect(() => {
    const context = ref.current.getContext('2d')
    const image = context.createImageData(w, h)
    pixels.forEach((x, i) => {
      const rgb = x == null ? missing : paint(x, i)
      image.data.set(rgb, 4 * i)
      image.data[4 * i + 3] = 255
    })
    context.putImageData(image, 0, 0)
  }, [w, h, pixels, paint])
  function click(e) {
    if (!select) return
    const rect = ref.current.getBoundingClientRect()
    const x = Math.floor((w * (e.clientX - rect.left)) / rect.width)
    const y = Math.floor((h * (e.clientY - rect.top)) / rect.height)
    select([clamp(y, 0, h - 1), clamp(x, 0, w - 1)])
  }
  function key(e) {
    const delta = { ArrowLeft: [0, -1], ArrowRight: [0, 1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[e.key]
    if (!select || !delta) return
    e.preventDefault()
    select([clamp(point[0] + delta[0], 0, h - 1), clamp(point[1] + delta[1], 0, w - 1)])
  }
  const marker = ([y, x]) => ({
    top: (100 * (y + 0.5)) / h + '%',
    left: (100 * (x + 0.5)) / w + '%',
  })
  return (
    <div className="lab-raster">
      <div className="lab-heading">{title}</div>
      <div className="lab-image" style={{ aspectRatio: w + '/' + h }}>
        <canvas
          ref={ref}
          width={w}
          height={h}
          onClick={click}
          onKeyDown={key}
          role={select ? 'application' : 'img'}
          aria-label={title + (select ? '. Select a pixel or use arrow keys.' : '')}
          tabIndex={select ? 0 : undefined}
        />
        {point && <i style={marker(point)} />}
        {flag && <i className="lab-flag" style={marker(flag)} />}
      </div>
      <div className="lab-caption">{caption}</div>
    </div>
  )
}

// Plane arrays are row-major. X changes fastest in a ZYX volume.
function plane(data, name, z) {
  const n = data.shape[1] * data.shape[2]
  return data[name].slice(z * n, (z + 1) * n)
}
function rowSection(data, name, row) {
  const [depth, h, w] = data.shape
  return Array.from({ length: depth }, (_, z) => {
    const first = (z * h + row) * w
    return data[name].slice(first, first + w)
  }).flat()
}
function Slice({ value, set, data, max = data.shape[0] - 1 }) {
  return (
    <Range
      label="Local Z plane"
      min={0}
      max={max}
      value={value}
      set={set}
      display={value + ' / ' + max}
    />
  )
}

function Maps({ data, left, right, raster = false, note, summary, children }) {
  const shape = raster ? data.raster : data.shape.slice(1)
  const [point, select] = useState(raster ? data.review : [40, 40])
  const [y, x] = point
  const i = y * shape[1] + x
  const panels = [left, right]
  const probe = panels.map(({ pixels, value }) =>
    pixels[i] == null ? '—' : value ? value(pixels[i]) : fmt(pixels[i], 5),
  )
  return (
    <>
      <div className="lab-pair">
        {panels.map((panel, index) => (
          <Raster key={index} shape={shape} point={point} select={select} {...panel} />
        ))}
      </div>
      <div className="lab-probe" aria-live="polite">
        Select a pixel · Row {y}, column {x} · {probe.join(' / ')}
      </div>
      <Result summary={summary} note={note}>
        {children}
      </Result>
    </>
  )
}

function Calibration({ data, failure }) {
  const [z, set] = useState(8)
  const offset = failure ? data.sourceDepth : 0
  const depth = z + offset
  const [ceiling, contrast] = useState(220)
  const paint = (v) => grey((v * 220) / ceiling)
  return (
    <Maps
      data={data}
      left={{
        title: failure ? 'Requested plane' : 'First retained plane',
        pixels: plane(data, 'ct', failure ? z : 0),
        paint,
        caption: 'Source depth ' + (data.sourceDepth + (failure ? z : 0)),
      }}
      right={{
        title: failure ? 'Duplicate offset' : 'Selected plane',
        pixels: plane(data, 'ct', depth),
        paint,
        caption: 'Source depth ' + (data.sourceDepth + depth),
      }}
      summary={'Local Z = ' + depth + ' · ' + fmt(depth * data.pitch) + ' µm from the first plane'}
      note={
        failure
          ? 'Adding the source offset twice moves the section by ' +
            fmt(offset * data.pitch) +
            ' µm. Both images use the same contrast.'
          : 'Local index zero is source depth 6. The contrast control leaves the intensity readings unchanged.'
      }
    >
      <Slice data={data} value={z} set={set} max={data.shape[0] - 1 - offset} />
      <Range label="White point" min={70} max={300} value={ceiling} set={contrast} />
    </Maps>
  )
}

function Predictions({ data, failure }) {
  const [z, set] = useState(8)
  const [columns, shift] = useState(6)
  const [blend, mix] = useState(100)
  const ct = plane(data, 'ct', z)
  const prob = plane(data, 'prob', z)
  const moved = prob.map((_, i) => (i % data.shape[2] < columns ? null : prob[i - columns]))
  const sums = moved.reduce(
    ([sum, n], v, i) => (v == null ? [sum, n] : [sum + Math.abs(v - prob[i]), n + 1]),
    [0, 0],
  )
  const color = gradient(0, 1)
  const paint = (v, i) => color(v).map((c) => (c * blend) / 100 + grey(ct[i])[0] * (1 - blend / 100))
  return (
    <Maps
      data={data}
      left={
        failure
          ? { title: 'WSM v3', pixels: prob, paint: color, caption: 'Original probability' }
          : { title: 'CT section', pixels: ct, paint: grey, caption: 'Intensity · 0 to 220' }
      }
      right={{
        title: failure ? 'Shifted right' : 'WSM v3 overlay',
        pixels: failure ? moved : prob,
        paint: failure ? color : paint,
        caption: 'Probability · purple 0 to yellow 1',
      }}
      summary={
        failure
          ? 'Mean absolute change · ' + fmt(sums[0] / sums[1], 4)
          : 'Peak probability · ' + fmt(Math.max(...prob), 4)
      }
      note={
        failure
          ? 'Compare the shared columns. The blank strip has no source. An unchanged shape cannot establish alignment.'
          : 'The probe reads CT intensity and band probability. WSM uses one padded window. The classical solver uses the CT directly.'
      }
    >
      <Slice data={data} value={z} set={set} />
      {failure ? (
        <Range label="Column shift" min={1} max={20} value={columns} set={shift} />
      ) : (
        <Range label="Map opacity" min={0} max={100} value={blend} set={mix} display={blend + '%'} />
      )}
    </Maps>
  )
}

function Preparation({ data, failure }) {
  const [z, set] = useState(8)
  const observed = plane(data, 'observed', z)
  const target = plane(data, 'target', z)
  const peak = Math.max(...target)
  const falseNodes = plane(data, 'weights', z).map((w, i) => Number(w > 0 && !observed[i]))
  const mask = {
    title: 'Observation mask',
    pixels: observed,
    paint: (v) => (v ? teal : [33, 47, 68]),
    caption: 'Teal · observed',
  }
  return (
    <Maps
      data={data}
      left={
        failure
          ? mask
          : {
              title: 'Target magnitude',
              pixels: target,
              paint: gradient(0, peak),
              caption: '0 to ' + fmt(peak, 5) + ' raw units/µm',
            }
      }
      right={
        failure
          ? {
              title: 'Weight as support',
              pixels: falseNodes,
              paint: (v) => (v ? orange : [33, 47, 68]),
              caption: 'Orange · false support',
            }
          : mask
      }
      summary={
        count(total(failure ? falseNodes : observed)) +
        (failure ? ' extra nodes' : ' observed nodes') +
        ' in this plane'
      }
      note={
        failure
          ? 'A positive weight can occur outside observation support. Check the mask before you extract the surface.'
          : 'The classical CT method supplies this mask. The model output in step 02 belongs to a separate run.'
      }
    >
      <Slice data={data} value={z} set={set} />
    </Maps>
  )
}

function Field({ data, failure }) {
  const [z, set] = useState(8)
  const field = plane(data, 'field', z)
  const partial = plane(data, 'partial', z)
  const error = field.map((v, i) => Math.abs(v - partial[i]))
  const [max, min] = [Math.max(...field), Math.min(...field)]
  const peak = Math.max(...error)
  const paint = gradient(min, max)
  const trial = {
    title: 'Partial checkpoint',
    pixels: partial,
    paint,
    caption: 'Nine windows · one sweep',
  }
  return (
    <Maps
      data={data}
      left={
        failure
          ? trial
          : { title: 'Converged field', pixels: field, paint, caption: 'One window · reference' }
      }
      right={
        failure
          ? {
              title: 'Absolute difference',
              pixels: error,
              paint: gradient(0, peak, [
                [30, 25, 65],
                [192, 61, 73],
                [255, 214, 100],
              ]),
              caption: '0 to ' + fmt(peak, 4) + ' raw units',
            }
          : trial
      }
      summary={
        'Global residuals · reference ' +
        data.residual.toExponential(2) +
        ' · partial ' +
        fmt(data.partialResidual)
      }
      note={
        failure
          ? 'Bright seams show the difference from the reference. The partial solve lacks global convergence. Keep it out of extraction.'
          : 'Both images use the reference range of ' +
            fmt(min) +
            ' to ' +
            fmt(max) +
            ' raw units. Values outside this range use the endpoint colors.'
      }
    >
      <Slice data={data} value={z} set={set} />
    </Maps>
  )
}

function Extraction({ data, failure }) {
  const [[row, col], select] = useState([40, 16])
  const [level, set] = useState(0.5)
  const [d, h, w] = data.shape
  const field = rowSection(data, 'field', row)
  const support = rowSection(data, 'observed', row)
  const [min, max] = useMemo(
    () => [
      data.field.reduce((a, b) => Math.min(a, b), Infinity),
      data.field.reduce((a, b) => Math.max(a, b), -Infinity),
    ],
    [data],
  )
  const requested = failure ? max + 1 : level
  // Trace the first supported Z crossing at each XY position. The solver is not rerun.
  const depths = useMemo(() => {
    const n = h * w
    const hits = Array(n).fill(null)
    for (let i = 0; i < data.field.length - n; i++) {
      const pixel = i % n
      if (hits[pixel] != null || !data.observed[i] || !data.observed[i + n]) continue
      const a = data.field[i],
        b = data.field[i + n]
      if (crosses(a, b, requested)) hits[pixel] = Math.floor(i / n) + (requested - a) / (b - a)
    }
    return hits
  }, [data, h, w, requested])
  const hit = depths[row * w + col]
  // Interpolate supported grid edges in a single XZ section. No mesh connectivity is inferred.
  const points = []
  function edge(i, j, dx, dz) {
    if (!support[i] || !support[j] || !crosses(field[i], field[j], requested)) return
    const t = (requested - field[i]) / (field[j] - field[i])
    points.push([(i % w) + t * dx, Math.floor(i / w) + t * dz])
  }
  field.forEach((_, i) => {
    if (i % w < w - 1) edge(i, i + 1, 1, 0)
    if (i + w < field.length) edge(i, i + w, 0, 1)
  })
  return (
    <>
      <div className="lab-pair">
        <Raster
          shape={[h, w]}
          title="CT · local plane 8"
          pixels={plane(data, 'ct', 8)}
          paint={grey}
          point={[row, col]}
          select={select}
          caption="Select a point to change the section"
        />
        <Raster
          shape={[h, w]}
          title="First supported Z crossing"
          pixels={depths}
          paint={gradient(0, d - 1)}
          point={[row, col]}
          select={select}
          caption="Local Z · purple 0 to yellow 16"
        />
      </div>
      <div className="lab-probe" aria-live="polite">
        Row {row}, column {col} · {hit == null ? 'No Z crossing' : 'Z = ' + fmt(hit)}
      </div>
      <div className="lab-section">
        <div className="lab-heading">Field · XZ section at row {row}</div>
        <div className="lab-image">
          <Raster shape={[d, w]} pixels={field} title="Raw field" paint={gradient(min, max)} />
          <svg viewBox={[-0.5, -0.5, w, d].join(' ')} aria-label="Supported crossings" role="img">
            {points.map(([x, y], i) => (
              <circle key={i} cx={x} cy={y} r=".32" stroke="#102032" strokeWidth=".1" fill="white" />
            ))}
          </svg>
        </div>
        <div className="lab-caption">
          Raw W · {fmt(min)} to {fmt(max)} · White dots mark supported edge crossings
        </div>
      </div>
      <Result
        summary={
          'Requested level ' + fmt(requested) + ' · ' + points.length + ' crossings in this section'
        }
        note={
          failure
            ? 'The level exceeds the global maximum by one raw unit. The native extractor rejected this request.'
            : 'Change the level to inspect the grid edges. Only level 0.5 has a saved mesh with 42,774 faces. Open step 06 to rotate it.'
        }
      >
        <Range
          label="CT row"
          min={0}
          max={data.shape[1] - 1}
          value={row}
          set={(r) => select([r, col])}
        />
        {!failure && (
          <Range
            label="Raw level"
            min={Math.floor(min * 100) / 100}
            max={Math.ceil(max * 100) / 100}
            value={level}
            set={set}
            step={0.01}
          />
        )}
      </Result>
    </>
  )
}

function Rendering({ data, failure }) {
  const [layer, set] = useState(failure ? 0 : 2)
  const mask = data.valid[layer]
  const lost = data.covered.map((v, i) => (v ? 1 - mask[i] : null))
  const missingCount = total(data.covered) - total(mask)
  const offset = fmt((layer - 1) * data.pitch) + ' µm'
  const sample = {
    title: 'Layer at ' + offset,
    pixels: data.layers[layer],
    paint: grey,
    caption: count(total(mask)) + ' valid samples',
  }
  return (
    <Maps
      data={data}
      raster
      left={
        failure
          ? sample
          : {
              title: 'Center layer',
              pixels: data.layers[1],
              paint: grey,
              caption: '0 µm · intensity 0 to 220',
            }
      }
      right={
        failure
          ? {
              title: 'Missing samples',
              pixels: lost,
              paint: (v) => (v ? orange : [36, 59, 79]),
              caption: 'Orange · missing inside geometry',
            }
          : sample
      }
      summary={
        count(missingCount) + ' of ' + count(total(data.covered)) + ' covered pixels lack a sample'
      }
      note={
        failure
          ? 'The layer mask excludes these samples. A missing value cannot supply a zero intensity.'
          : 'Switch between offsets along the local normal. The geometry mask stays fixed. A dash means no sample.'
      }
    >
      <Range label="Normal offset" min={0} max={2} value={layer} set={set} display={offset} />
    </Maps>
  )
}

function Verification({ data, failure }) {
  const [level, set] = useState(failure ? 0.55 : 0.5)
  const errors = data.values.map((v) => (v == null ? null : Math.abs(v - level)))
  const exceeded = errors.map((v) => (v == null ? null : Number(v > data.limit)))
  const countAbove = total(exceeded)
  return (
    <Maps
      data={data}
      raster
      left={{
        title: 'W at vertices',
        pixels: data.values,
        paint: gradient(0.5 - data.limit, 0.5 + data.limit, [
          [49, 115, 196],
          [244, 248, 251],
          [194, 49, 57],
        ]),
        caption: 'Blue 0.497 · red 0.503',
      }}
      right={
        failure
          ? {
              title: 'Above tolerance',
              pixels: exceeded,
              paint: (v) => (v ? orange : teal),
              caption: 'Orange · exceeds ' + data.limit + ' turns',
            }
          : {
              title: 'Absolute error',
              pixels: errors,
              paint: gradient(0, data.limit, [
                [30, 27, 69],
                [194, 73, 119],
                [255, 217, 86],
              ]),
              caption: 'Yellow ≥ ' + data.limit + ' turns',
            }
      }
      summary={
        count(countAbove) +
        ' vertices above ' +
        data.limit +
        ' turns · peak ' +
        fmt(Math.max(...errors), 5)
      }
      note={
        'This preview tests vertices. At level 0.5 the native audit also checks triangle centers. ' +
        data.unobservedCenters +
        ' center lacks full support.'
      }
    >
      <Range
        label="Requested level"
        min={0.49}
        max={0.55}
        step={0.001}
        value={level}
        set={set}
        display={level.toFixed(3)}
      />
    </Maps>
  )
}

// The TIFF coordinates in the private payload are already in local CT voxel units.
function interpolate(data, x, y, z) {
  const [d, h, w] = data.shape
  if (x < 0 || x > w - 1 || y < 0 || y > h - 1 || z < 0 || z > d - 1) return null
  const i = Math.min(Math.floor(x), w - 2)
  const j = Math.min(Math.floor(y), h - 2)
  const k = Math.min(Math.floor(z), d - 2)
  let value = 0
  for (const a of [0, 1])
    for (const b of [0, 1])
      for (const c of [0, 1]) {
        const weight = (a ? x - i : 1 - x + i) * (b ? y - j : 1 - y + j) * (c ? z - k : 1 - z + k)
        value += weight * data.ct[((k + c) * h + j + b) * w + i + a]
      }
  return value
}

function Review({ data, failure }) {
  const [point, select] = useState(data.review)
  const [delta, set] = useState(2)
  const [row, col] = point
  const i = row * data.raster[1] + col
  const [x, y, z] = data.xyz.slice(3 * i, 3 * i + 3)
  const covered = !!data.covered[i]
  const sample = covered ? interpolate(data, x, y, z) : null
  const shifted = covered ? interpolate(data, x, y, z + delta) : null
  const value = (n) => (n == null ? 'outside the scan' : fmt(n, 2))
  const [depth, h, w] = data.shape
  return (
    <>
      <div className="lab-pair">
        <Raster
          title="Center layer"
          pixels={data.layers[1]}
          paint={grey}
          shape={data.raster}
          select={select}
          point={point}
          caption={'Row ' + row + ' · column ' + col}
        />
        {covered && !failure && (
          <Raster
            title="Nearest XY section"
            pixels={plane(data, 'ct', Math.round(z))}
            shape={[h, w]}
            paint={grey}
            point={[y, x]}
            caption={'Local plane ' + Math.round(z)}
          />
        )}
        {covered && failure && (
          <Raster
            title="Nearest XZ section"
            pixels={rowSection(data, 'ct', Math.round(y))}
            shape={[depth, w]}
            paint={grey}
            point={[z, x]}
            flag={shifted == null ? null : [z + delta, x]}
            caption={'Orange · +' + fmt(delta * data.pitch) + ' µm'}
          />
        )}
        {!covered && <div className="lab-caption">Outside the chart. Select a covered pixel.</div>}
      </div>
      <div className="lab-probe">
        Select a pixel on the center layer or move the marker with the arrow keys.
      </div>
      <Result
        summary={
          !covered
            ? 'No geometry at this position'
            : 'CT ' +
              value(sample) +
              (failure ? ' · shifted CT ' + value(shifted) : ' · layer ' + value(data.layers[1][i]))
        }
        note="The intensity uses trilinear interpolation. The section uses the nearest plane or row. Physical identity remains unassessed."
      >
        {covered && (
          <div className="lab-position">
            Local ZYX · {fmt(z)}, {fmt(y)}, {fmt(x)}
          </div>
        )}
        {failure && (
          <Range
            label="Depth error"
            min={1}
            max={6}
            value={delta}
            set={set}
            display={delta + ' samples'}
          />
        )}
      </Result>
    </>
  )
}

const measured = {
  calibration: Calibration,
  predictions: Predictions,
  preparation: Preparation,
  field: Field,
  extraction: Extraction,
  rendering: Rendering,
  verification: Verification,
  review: Review,
}

export function Measured({ stage, data, failure }) {
  const Example = measured[stage]
  return <Example data={data} failure={failure} />
}
