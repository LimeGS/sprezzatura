// Inspect the connected Linux socket. Its pathname cannot establish daemon identity.
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (argc != 2 || std::strlen(argv[1]) >= sizeof(address.sun_path)) return 1;
    std::strcpy(address.sun_path, argv[1]);
    alarm(5);
    const int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    ucred peer{};
    socklen_t size = sizeof(peer);
    if (fd < 0 || connect(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) ||
        getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &peer, &size) || size != sizeof(peer) ||
        peer.pid <= 0) {
        std::perror("Docker socket credentials");
        return 1;
    }
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/%d/cgroup", peer.pid);
    auto* group = std::fopen(path, "r");
    char line[4096];
    if (!group || !std::fgets(line, sizeof(line), group) || !std::strchr(line, '\n')) return 1;
    return std::printf("%u %s", peer.uid, line) < 0;
}
