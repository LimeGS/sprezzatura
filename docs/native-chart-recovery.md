# Resume from a Flatboi chart

Stop the writer. Keep the original untextured OBJ and a trusted copy of
the two SHA-256 values. Save a request beside the original OBJ.

```json
{
  "schema":"sprezzatura-chart-recovery-v1",
  "source":"historical-run",
  "original":"input.obj",
  "identity_sha256":"replace with the SHA-256 of IDENTITY.json",
  "latest_sha256":"replace with the SHA-256 of LATEST.json"
}
```

Run `sprezzatura recover-chart --config request.json --output recovered`.
Use a new directory outside the source. The original OBJ path is relative
to the request. The checkpoint needs a matching batch receipt, valid
positive energy, 1 to 200 iterations and a matching identity. The command
checks the original digest, geometry, face order, checkpoint OBJ digest,
UV orientation and contacts. It never starts a historical executable.

Use `recovered/mesh.obj` in a [new SLIM recipe](native-disk.md) with
`surface.seed` set to `existing`. The new solver starts from the recovered
UV coordinates. It reconstructs its internal state. Verify metric quality
and sample the CT again. This import does not authorize reuse of old PNG
tiles or validate a historical binary. The native OBJ limits apply.
