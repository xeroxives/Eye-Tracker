#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include "core/shm.h"
#include <windows.h>
#include <process.h>
#include <atomic>
#include <cstring>
#include <algorithm>

namespace gaze {

    bool Shm::create(const Config& c) {
        h = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0, sizeof(GazeShm), GAZE_SHM_NAME);
        if (!h) { GLOG("CreateFileMapping failed: %lu", GetLastError()); return false; }
        s = (GazeShm*)MapViewOfFile((HANDLE)h, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(GazeShm));
        if (!s) return false;
        std::memset(s, 0, sizeof(GazeShm));
        s->header.magic = GAZE_SHM_MAGIC; s->header.version = GAZE_SHM_VERSION;
        s->header.total_size = sizeof(GazeShm);
        s->header.screen_w = c.screen.width; s->header.screen_h = c.screen.height;
        s->header.engine_pid = _getpid(); s->header.start_ns = (uint64_t)nowNs();
        s->style.color_rgba = c.rgba; s->style.radius_px = c.radius;
        s->style.style = c.style; s->style.opacity = c.opacity;
        s->control.state = ST_RUNNING;
        return true;
    }
    void Shm::destroy() {
        if (s) { UnmapViewOfFile(s); s = nullptr; }
        if (h) { CloseHandle((HANDLE)h); h = nullptr; }
    }
    void Shm::publish(const Sample& x, uint32_t cp, uint32_t cpt) noexcept {
        if (!s) return;
        GazeResult* r = &s->result;
        std::atomic_ref<uint32_t> seq(r->seq);
        uint32_t v = seq.load(std::memory_order_relaxed);
        seq.store(v + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        const float sw = s->header.screen_w ? (float)s->header.screen_w : 1.f;
        const float sh = s->header.screen_h ? (float)s->header.screen_h : 1.f;
        r->valid = x.valid; r->x_px = x.x; r->y_px = x.y;
        r->x_norm = x.x / sw; r->y_norm = x.y / sh;
        r->confidence = x.conf; r->fps = x.fps; r->latency_ms = x.latency;
        r->head_pose_status = x.status; r->flags = x.flags; r->timestamp_ns = x.ts;
        r->frame_id = ++frames; r->ipd_px = x.ipd;
        r->calib_progress = cp; r->calib_point = cpt;
        std::atomic_thread_fence(std::memory_order_release);
        seq.store(v + 2, std::memory_order_release);
    }
    uint32_t Shm::poll(int32_t& arg) noexcept {
        if (!s) return CMD_NONE;
        uint32_t v = std::atomic_ref<uint32_t>(s->control.cmd_seq).load(std::memory_order_acquire);
        if (v == lastCmd) return CMD_NONE;
        lastCmd = v; arg = s->control.arg0; return s->control.cmd;
    }
    void Shm::ack(uint32_t seq) noexcept {
        if (s) std::atomic_ref<uint32_t>(s->control.ack_seq).store(seq, std::memory_order_release);
    }
    void Shm::state(uint32_t st, uint32_t err) noexcept {
        if (!s) return;
        std::atomic_ref<uint32_t>(s->control.state).store(st, std::memory_order_release);
        s->control.error_code = err;
    }

    int monitorShm() {
        HANDLE h = OpenFileMappingA(FILE_MAP_READ, FALSE, GAZE_SHM_NAME);
        if (!h) { GLOG("shm not found - start engine first"); return 1; }
        GazeShm* s = (GazeShm*)MapViewOfFile(h, FILE_MAP_READ, 0, 0, sizeof(GazeShm));
        if (!s) { CloseHandle(h); return 1; }
        if (s->header.magic != GAZE_SHM_MAGIC || s->header.total_size != sizeof(GazeShm)) {
            GLOG("bad shm header"); UnmapViewOfFile(s); CloseHandle(h); return 1;
        }
        std::printf("shm OK: screen %ux%u, engine pid %u\n",
            s->header.screen_w, s->header.screen_h, s->header.engine_pid);
        for (int i = 0; i < 300; i++) {
            GazeResult r; bool ok = false;
            for (int k = 0; k < 8; k++) {
                uint32_t a = std::atomic_ref<uint32_t>(s->result.seq).load(std::memory_order_acquire);
                if (a & 1) { YieldProcessor(); continue; }
                std::memcpy(&r, &s->result, sizeof r);
                std::atomic_thread_fence(std::memory_order_acquire);
                if (a == std::atomic_ref<uint32_t>(s->result.seq).load(std::memory_order_relaxed)) { ok = true; break; }
            }
            if (ok) std::printf("valid=%u x=%7.1f y=%7.1f conf=%.2f fps=%5.1f lat=%5.2f st=%u cal=%u/%u\n",
                r.valid, r.x_px, r.y_px, r.confidence, r.fps, r.latency_ms,
                r.head_pose_status, r.calib_progress, r.calib_point);
            Sleep(100);
        }
        UnmapViewOfFile(s); CloseHandle(h);
        return 0;
    }

} // namespace gaze