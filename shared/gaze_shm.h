#pragma once
#include <stdint.h>
#include <stddef.h>

#define GAZE_SHM_NAME "Local\\GazeTracker.v1"
#define GAZE_SHM_MAGIC 0x47415A45u
#define GAZE_SHM_VERSION 1u

enum { HP_OK = 0, HP_FALLBACK = 1, HP_LOST = 2, HP_STEREO_DEGRADED = 3, HP_NO_CALIB = 4 };
enum { F_STEREO = 1, F_DEPTH_COMP = 2, F_TRANS_COMP = 4, F_FALLBACK_ACTIVE = 8 };
enum { CMD_NONE = 0, CMD_START_CALIB = 1, CMD_CANCEL_CALIB = 2, CMD_SHUTDOWN = 3 };
enum { ST_STOPPED = 0, ST_RUNNING = 1, ST_CALIBRATING = 2, ST_ERROR = 3 };

typedef struct GazeHeader {           /* offset 0, 64 B */
	uint32_t magic, version, total_size;
	uint32_t screen_w, screen_h, engine_pid;
	uint64_t start_ns;
	uint8_t  reserved[32];
} GazeHeader;

typedef struct GazeResult {           /* offset 64, 128 B */
	uint32_t seq;                       /* seqlock: нечётное = идёт запись */
	uint32_t valid;
	float x_px, y_px, x_norm, y_norm;
	float confidence, fps, latency_ms;
	uint32_t head_pose_status, flags;
	int64_t  timestamp_ns;
	uint32_t frame_id; float ipd_px;
	uint32_t dropped_frames, calib_progress, calib_point;
	uint8_t  reserved[52];
} GazeResult;

typedef struct GazeStyle {            /* offset 192, 64 B */
	uint32_t color_rgba; float radius_px; uint32_t style; float opacity;
	uint8_t reserved[48];
} GazeStyle;

typedef struct GazeControl {          /* offset 256, 64 B */
	uint32_t cmd_seq, cmd; int32_t arg0;
	uint32_t ack_seq, state, error_code;
	uint8_t reserved[40];
} GazeControl;

typedef struct GazeShm { GazeHeader header; GazeResult result; GazeStyle style; GazeControl control; } GazeShm;

#ifdef __cplusplus
static_assert(sizeof(GazeHeader) == 64);
static_assert(sizeof(GazeResult) == 128);
static_assert(offsetof(GazeResult, timestamp_ns) == 48);
static_assert(sizeof(GazeStyle) == 64);
static_assert(sizeof(GazeControl) == 64);
static_assert(sizeof(GazeShm) == 320);
#endif