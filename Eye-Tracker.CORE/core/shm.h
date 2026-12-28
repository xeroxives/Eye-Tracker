#pragma once
#include "core/types.h"
namespace gaze {
	class Shm {
		void* h = nullptr; GazeShm* s = nullptr;
		uint32_t lastCmd = 0; uint32_t frames = 0;
	public:
		bool create(const Config& c);
		void destroy();
		void publish(const Sample& x, uint32_t calProg, uint32_t calPt) noexcept;
		uint32_t poll(int32_t& arg) noexcept;
		void ack(uint32_t seq) noexcept;
		void state(uint32_t st, uint32_t err = 0) noexcept;
		~Shm() { destroy(); }
	};
	int monitorShm();
}