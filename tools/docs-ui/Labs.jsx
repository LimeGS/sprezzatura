import React, { useState } from 'react'
import { RotateCcw } from 'lucide-react'
import { Synthetic } from './Synthetic.jsx'
import { Measured } from './Measured.jsx'
import './labs.css'

// The key also resets local controls when private data arrives after the initial render.
export function Lab({ stage, mode, data }) {
  const [revision, reset] = useState(0)
  const failure = mode === 'fail'
  const real = mode !== 'synthetic' && data != null
  if (mode === 'ct' && !real) {
    return <p role="status">Run the real CT notebook to build the private guide.</p>
  }
  const View = real ? Measured : Synthetic
  return (
    <div className="lab-shell" data-lab={stage} data-case={mode}>
      <div className="lab-frame">
        <div className="lab-meta">
          <span>
            <i />
            {real ? 'PHerc0139 · w035' : 'Synthetic patch'}
          </span>
          {failure && <strong>Failure example</strong>}
          <button
            type="button"
            aria-label="Reset example"
            title="Reset example"
            onClick={() => reset((n) => n + 1)}
          >
            <RotateCcw size={16} />
          </button>
        </div>
        <View
          key={[stage, mode, real, revision].join('-')}
          stage={stage}
          data={data}
          failure={failure}
        />
      </div>
    </div>
  )
}
