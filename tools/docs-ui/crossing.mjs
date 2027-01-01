// The tetrahedral mesh reader in mesh.cpp assigns equality to the low side.
export function crosses(a, b, level) {
  return a <= level !== b <= level;
}
