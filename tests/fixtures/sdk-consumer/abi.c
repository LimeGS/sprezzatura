#include <sprezzatura/sprezzatura.h>

int check_abi(void) {
    return sz_abi_version_v1() == SZ_ABI_VERSION;
}
