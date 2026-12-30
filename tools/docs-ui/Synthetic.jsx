import React, { useState } from 'react'
import { Range, Result, fmt } from './LabControls.jsx'

const aqua = '#56e9d7'
const amber = '#ffab69'
const blue = '#6bafff'
const white = '#e6efff'
const dim = '#819bb7'
const steps = (n) => Array.from({ length: n }, (_, i) => i)

function Plot({ label, children }) {
  return (
    <svg className="lab-sketch" viewBox="0 0 540 225" role="img" aria-label={label}>
      {children}
    </svg>
  )
}

function Text({ x, y, color = white, children }) {
  return (
    <text x={x} y={y} textAnchor="middle" fill={color}>
      {children}
    </text>
  )
}

function Line({ a, b, color = dim, dashed = false }) {
  return (
    <line
      x1={a[0]}
      y1={a[1]}
      x2={b[0]}
      y2={b[1]}
      stroke={color}
      strokeWidth={dashed ? 1.4 : 2.5}
      strokeDasharray={dashed ? '5 4' : undefined}
    />
  )
}

function Dot({ x, y, color = aqua }) {
  return (
    <g>
      <circle cx={x} cy={y} r={12} fill={color} opacity={0.16} />
      <circle cx={x} cy={y} r={5.5} stroke={color} fill="#14243a" strokeWidth={3} />
    </g>
  )
}

function Calibration({ failure }) {
  const [index, set] = useState(7)
  const x = 10 + 2 * index
  const displacement = 2 * index
  const marker = 51 + 18 * index
  const duplicate = marker + 18 * index
  return (
    <>
      <Plot label="The crop starts at the selected X index in the source grid.">
        <Text x={270} y={23}>
          Full CT grid · X spacing 2 µm
        </Text>
        {steps(25).map((i) => (
          <g key={i}>
            <Line a={[51 + 18 * i, 79]} b={[51 + 18 * i, 151]} dashed />
            {i % 4 === 0 && (
              <Text x={51 + 18 * i} y={179}>
                {10 + 2 * i}
              </Text>
            )}
          </g>
        ))}
        {steps(5).map((i) => (
          <Line key={i} a={[51, 79 + 18 * i]} b={[483, 79 + 18 * i]} dashed />
        ))}
        <rect x={marker} width={72} y={79} height={72} stroke={aqua} strokeWidth={2} fill="#2dd4bf40" />
        <Dot x={marker} y={115} />
        <Text x={marker + 17} y={62} color={aqua}>
          X {x}
        </Text>
        {failure && (
          <>
            <Line a={[marker, 115]} b={[duplicate, 115]} color={amber} />
            <Dot x={duplicate} y={115} color={amber} />
            <Text x={duplicate} y={62} color={amber}>
              X {x + displacement}
            </Text>
          </>
        )}
        <Text x={270} y={210} color={dim}>
          Physical X (µm)
        </Text>
      </Plot>
      <Result
        summary={'Crop origin · XYZ (' + x + ', 26, 50) µm'}
        note={
          failure
            ? 'A second displacement moves X to ' +
              (x + displacement) +
              ' µm. Apply the crop offset once.'
            : 'Add the index times the spacing to the source origin. The source X origin is 10 µm.'
        }
      >
        <Range label="Crop X index" value={index} min={4} max={12} set={set} />
      </Result>
    </>
  )
}

function Pair({ failure }) {
  const [y, set] = useState(32)
  const b = failure ? 375 : 165
  const color = failure ? amber : aqua
  const end = 173 - 14 * (y - 26)
  return (
    <>
      <Plot label="A fibre pair along Y or a false link between sheets separated by eight micrometres.">
        {[165, 375].map((x, i) => (
          <g key={i}>
            <Text x={x} y={25}>
              X = {27 + 8 * i} µm
            </Text>
            <rect x={x - 32} y={38} width={64} height={157} rx={8} fill="#4585fd35" />
            {steps(7).map((j) => (
              <path
                key={j}
                fill="none"
                stroke="#5395dd"
                strokeOpacity=".65"
                d={'M ' + (x - 24 + j * 8) + ' 40 q -6 42 0 80 t 0 73'}
              />
            ))}
          </g>
        ))}
        <Line a={[165, 173]} b={[b, end]} color={color} />
        <Dot x={165} y={173} />
        <Text x={95} y={178}>
          A
        </Text>
        <Dot x={b} y={end} color={color} />
        <Text x={b + 60} y={end + 6} color={color}>
          B
        </Text>
        <Line a={[165, 209]} b={[375, 209]} dashed />
        <Text x={270} y={201} color={dim}>
          8 µm
        </Text>
      </Plot>
      <Result
        summary={
          'B · XYZ (' + (failure ? 35 : 27) + ', ' + y + ', 55) µm · ' + (failure ? '1 turn' : '0 turns')
        }
        note={
          failure
            ? 'The link crosses one sheet interval. Moving B along Y cannot correct the X error.'
            : 'The fibre pair stays on the same ideal sheet. The field changes only along X.'
        }
      >
        <Range label="B along Y" min={28} max={34} value={y} set={set} display={y + ' µm'} />
      </Result>
    </>
  )
}

function Preparation({ failure }) {
  const [scale, set] = useState(2)
  const slope = scale / 8
  const applied = failure ? 1 / 8 : slope
  return (
    <>
      <Plot label="Convert one turn per eight micrometres into a raw field gradient.">
        <Text x={270} y={24}>
          Change in W over 8 µm
        </Text>
        <Line a={[72, 48]} b={[72, 184]} />
        <Line a={[72, 184]} b={[464, 184]} />
        {steps(5).map((i) => (
          <g key={i}>
            <Text x={47} y={189 - i * 34} color={dim}>
              {i}
            </Text>
            <Line a={[72, 184 - i * 34]} b={[464, 184 - i * 34]} dashed />
            <Text x={72 + i * 98} y={211}>
              {i * 2} µm
            </Text>
          </g>
        ))}
        <Line a={[72, 184]} b={[464, 184 - scale * 34]} color={aqua} />
        <Dot x={464} y={184 - scale * 34} />
        {failure && (
          <>
            <Line a={[72, 184]} b={[464, 150]} color={amber} />
            <Dot x={464} y={150} color={amber} />
          </>
        )}
      </Plot>
      <Result
        summary={'Target X · ' + fmt(applied) + ' raw units/µm'}
        note={
          failure
            ? 'Orange omits the scale factor. The correct gradient in cyan is ' +
              fmt(slope) +
              ' raw units/µm.'
            : 'Divide the raw change for one turn by the distance between sheets. The Y and Z components are zero.'
        }
      >
        <Range label="Raw units per turn" min={failure ? 2 : 1} max={4} value={scale} set={set} />
      </Result>
    </>
  )
}

function Field({ failure }) {
  const [ref, set] = useState(failure ? 7 : 0)
  const y = (w) => 173 - (133 * w) / (ref + 2)
  const level = failure ? 0.75 : ref + 0.75
  const crosses = level >= ref
  return (
    <>
      <Plot label="Five field values and a horizontal line at the requested raw level.">
        <Line a={[58, y(level)]} b={[482, y(level)]} dashed color={crosses ? blue : amber} />
        <Line a={[70, y(ref)]} b={[470, y(ref + 2)]} color={aqua} />
        {steps(5).map((i) => (
          <g key={i}>
            <Line a={[70 + i * 100, y(ref + 0.5 * i)]} b={[70 + i * 100, 185]} dashed />
            <Dot x={70 + i * 100} y={y(ref + 0.5 * i)} />
            <Text x={70 + i * 100} y={y(ref + 0.5 * i) - 18}>
              {fmt(ref + 0.5 * i)}
            </Text>
            <Text x={70 + i * 100} y={209} color={dim}>
              {24 + i * 2} µm
            </Text>
          </g>
        ))}
        {crosses && <Dot x={70 + (level - ref) * 200} y={y(level)} color={blue} />}
        <Text x={crosses ? 390 : 269} y={y(level) - 9} color={crosses ? blue : amber}>
          Level {fmt(level)}
        </Text>
      </Plot>
      <Result
        summary={crosses ? 'Crossing · X = 27 µm' : 'No crossing · level below the row'}
        note={
          failure
            ? 'The old level stays at 0.75. Use ' +
              fmt(ref + 0.75) +
              ' to recover the original crossing.'
            : 'The field and the level move together. The change across each edge stays at 0.5 raw units.'
        }
      >
        <Range label="First W value" min={failure ? 1 : 0} max={7} step={0.5} value={ref} set={set} />
      </Result>
    </>
  )
}

function Extraction({ failure }) {
  const [level, set] = useState(0.75)
  const fraction = (level - 0.5) / 0.5
  const x = 90 + 360 * fraction
  return (
    <>
      <Plot label="A level crossing requires two supported endpoints.">
        <Text x={90} y={45}>
          W = 0.5
        </Text>
        <Text x={450} y={45} color={failure ? amber : white}>
          {failure ? 'No support' : 'W = 1'}
        </Text>
        <Line a={[90, 120]} b={[450, 120]} dashed={failure} color={failure ? dim : aqua} />
        <Dot x={90} y={120} />
        <Dot x={450} y={120} color={failure ? amber : aqua} />
        <Text x={90} y={182}>
          26 µm
        </Text>
        <Text x={450} y={182}>
          28 µm
        </Text>
        <Line a={[x, 88]} b={[x, 155]} dashed={failure} color={failure ? amber : blue} />
        {!failure && <Dot x={x} y={120} color={blue} />}
        <Text x={x} y={78} color={failure ? amber : blue}>
          {fmt(level)}
        </Text>
      </Plot>
      <Result
        summary={
          failure
            ? 'Crossing omitted'
            : 'Fraction ' + fmt(fraction) + ' · X = ' + fmt(26 + fraction * 2) + ' µm'
        }
        note={
          failure
            ? 'The dashed line marks the requested fraction. Skip the edge when an endpoint lacks support.'
            : 'Interpolate the X position between the two endpoints. A level of 0.75 gives the midpoint.'
        }
      >
        <Range label="Raw level" min={0.51} max={0.99} step={0.01} value={level} set={set} />
      </Result>
    </>
  )
}

function Rendering({ failure }) {
  const [offset, set] = useState(failure ? -1 : 0)
  const sign = failure ? -1 : 1
  const x = 27 + offset * sign
  return (
    <>
      <Plot label="The normal sets the order of three layers along a linear intensity ramp.">
        <Text x={270} y={25} color={failure ? amber : aqua}>
          {failure ? 'Normal −X  ←' : 'Normal +X  →'}
        </Text>
        {steps(73).map((i) => {
          const v = 40 + (60 * i) / 72
          return (
            <rect
              key={i}
              x={88 + i * 5}
              y={73}
              height={87}
              width={5.5}
              fill={'rgb(' + [v, v, v].join(',') + ')'}
            />
          )
        })}
        {[26, 27, 28].map((pos, i) => (
          <g key={i}>
            <Text x={90 + 180 * i} y={60}>
              {40 + 30 * i}
            </Text>
            <Text x={90 + 180 * i} y={196} color={dim}>
              {pos} µm
            </Text>
          </g>
        ))}
        <Line
          a={[270 + 180 * offset * sign, 67]}
          b={[270 + 180 * offset * sign, 166]}
          color={failure ? amber : aqua}
        />
        <Dot x={270 + 180 * offset * sign} y={116} color={failure ? amber : aqua} />
      </Plot>
      <Result
        summary={'X = ' + x + ' µm · Intensity ' + (40 + 30 * (x - 26))}
        note={
          failure
            ? 'The reversed normal returns 100, 70 and 40. The center sample alone cannot expose the reversal.'
            : 'Offsets of −1, 0 and +1 µm give intensities of 40, 70 and 100.'
        }
      >
        <Range label="Layer offset" min={-1} max={1} value={offset} set={set} display={offset + ' µm'} />
      </Result>
    </>
  )
}

function Verification({ failure }) {
  const [limit, set] = useState(0.001)
  const error = failure ? 0.125 : 0
  const accepted = error <= limit
  return (
    <>
      <Plot label="Compare the exported field error in turns with the selected tolerance.">
        <Text x={270} y={32}>
          Absolute error (turns)
        </Text>
        <rect x={60} y={103} width={420} height={26} rx={3} fill="#863f37" />
        <rect x={60} y={103} width={2100 * limit} height={26} fill="#068375" />
        {steps(5).map((i) => (
          <Text key={i} x={60 + 105 * i} y={160}>
            {fmt(i * 0.05)}
          </Text>
        ))}
        <Line a={[60 + 2100 * limit, 93]} b={[60 + 2100 * limit, 139]} color={white} />
        <Dot x={60 + 2100 * error} y={116} color={accepted ? aqua : amber} />
        <Text x={60 + 2100 * error} y={76} color={accepted ? aqua : amber}>
          {error}
        </Text>
        <Text x={270} y={203} color={dim}>
          White line · limit
        </Text>
      </Plot>
      <Result
        summary={(accepted ? 'Within limit' : 'Above limit') + ' · ' + error + ' turns'}
        note={
          failure
            ? 'X moved from 27 to 28 µm. A limit of 0.125 turns or more admits this error.'
            : 'At X = 27 µm the field equals the requested level. Divide the raw error by two to get turns.'
        }
      >
        <Range label="Limit in turns" min={0.001} max={0.2} step={0.001} value={limit} set={set} />
      </Result>
    </>
  )
}

function Review({ failure }) {
  const [row, set] = useState(3)
  const x = 90 + 60 * row
  const y = 82 + 18 * Math.cos((row * Math.PI) / 6)
  return (
    <>
      <Plot label="Two schematic bands have the same intensity. Follow the selected band across rows.">
        {steps(7).map((i) => (
          <Text key={i} x={90 + 60 * i} y={208} color={dim}>
            {i}
          </Text>
        ))}
        {[0, 1].map((i) => (
          <g key={i}>
            <Text x={58} y={105 + i * 68}>
              {i ? 'B' : 'A'}
            </Text>
            <polyline
              stroke={i === 1 && failure ? amber : i === 0 ? aqua : blue}
              points={steps(61)
                .map((k) => [90 + 6 * k, 82 + i * 68 + 18 * Math.cos((k * Math.PI) / 60)].join(','))
                .join(' ')}
              strokeWidth={14}
              strokeOpacity={0.62}
              fill="none"
              strokeLinecap="round"
            />
            <Dot x={x} y={y + 68 * i} color={i === 1 && failure ? amber : white} />
            <Text x={x} y={y + 68 * i - 21}>
              70
            </Text>
          </g>
        ))}
        <Line a={[x, y + 10]} b={[x, y + 58]} color={failure ? amber : dim} dashed />
      </Plot>
      <Result
        summary={'Full CT index · ZYX (5, ' + row + ', 8.5) · XYZ (27, ' + (20 + 3 * row) + ', 55) µm'}
        note={
          failure
            ? 'A jump to B preserves intensity 70. Equal intensity cannot establish sheet identity.'
            : 'Trace A through adjacent rows. The bands are schematic. At row 3 the output voxel is (8.5, 4.5, 12.5).'
        }
      >
        <Range label="CT row" min={0} max={6} value={row} set={set} />
      </Result>
    </>
  )
}

const synthetic = {
  calibration: Calibration,
  predictions: Pair,
  preparation: Preparation,
  field: Field,
  extraction: Extraction,
  rendering: Rendering,
  verification: Verification,
  review: Review,
}

export function Synthetic({ stage, failure }) {
  const Example = synthetic[stage]
  return <Example failure={failure} />
}
