#pragma once
/// @file
/// @brief Durable prepared solve sessions with pinned generations.
///
/// Guide: docs/explanation/recovery.md

#include "wf/prepared.hpp"

namespace wf {
/// Read a WFROWS1 file into memory.
std::string read_problem(const char* path);
/// SHA-256 of bytes as lowercase hexadecimal.
std::string sha256(std::string_view bytes);

/// Hold a nonblocking directory lock for the lifetime of the session.
/// Readers share the lock. A writer holds it through load, advance and publish.
/// For a new session, supply an unused path and publish generation zero first.
class Session {
public:
    /// Open or create the session directory at path and take the lock.
    Session(const char* path, bool create, bool read_only);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    /// Load the generation named by CURRENT. If requested, copy its digest
    /// to generation. Check the returned state with Problem::verify.
    State load(const Problem& problem, std::string* generation = nullptr) const;
    /// Paged variant of load.
    PagedState load_paged(const Problem& problem, std::string* generation = nullptr) const;
    /// On a read-only source, validate a specific generation without consulting
    /// CURRENT. Transfer only its field. The result has a fresh cursor of zero.
    State restart(const Problem& problem, const std::string& generation, std::size_t& previous) const;
    /// Paged variant of restart.
    PagedState restart_paged(const Problem& problem, const std::string& generation,
                             std::size_t& previous) const;
    /// An existing writer must load CURRENT before publishing. A cursor may
    /// advance or repeat the same generation. Handles cannot cross fork().
    /// Return the generation digest after publication. If publication throws,
    /// check CURRENT before retrying. A failed sync can follow a rename.
    std::string publish(const Problem& problem, const PagedState& state) const;
    /// Publish a resident state. Same contract as the paged overload.
    std::string publish(const Problem& problem, const State& state) const;

private:
    struct Lease;
    std::unique_ptr<Lease> lease_;
    template<class S> S decode(const Problem& problem, const std::string& digest) const;
    template<class S> S restart_state(const Problem& problem, const std::string& generation,
                                      std::size_t& previous) const;
    template<class S> S load_state(const Problem& problem, std::string* generation) const;
    template<class S> std::string publish_state(const Problem& problem, const S& state) const;
};
}  // namespace wf
