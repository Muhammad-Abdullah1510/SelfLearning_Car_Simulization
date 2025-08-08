    def draw_ui(self):
        """Draw user interface on the right side."""
        x_offset = WINDOW_WIDTH - 300  # Move to right side
        y = 50

        # Controls
        controls = [
            "R: Reset",
            "S: Toggle Sensors",
            "N: Next Generation"
        ]
        for control in controls:
            text = self.small_font.render(control, True, WHITE)
            self.screen.blit(text, (x_offset, y))
            y += 25

        # Stats
        alive_count = sum(1 for car in self.ai_cars if car.alive)
        best_car = max(self.ai_cars, key=lambda c: c.fitness)

        stats = [
            f"Cars Alive: {alive_count}/{len(self.ai_cars)}",
            f"Best Distance: {best_car.distance_traveled:.1f}",
        ]
        y += 20
        for stat in stats:
            text = self.small_font.render(stat, True, WHITE)
            self.screen.blit(text, (x_offset, y))
            y += 25
        
        def run(self):
            """Main game loop."""
            while self.running:
                self.handle_events()
                self.update()
                self.draw()
                self.clock.tick(FPS)
            
            pygame.quit()