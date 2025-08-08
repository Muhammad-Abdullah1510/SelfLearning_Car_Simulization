import pygame
import math
import random
import numpy as np
from typing import List,Tuple

pygame.init()


WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 658
FPS = 60


WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (34, 139, 34)
GRAY = (128, 128, 128)
DARK_GRAY = (64, 64, 64)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
LIGHT_BLUE = (173, 216, 230)
ORANGE = (255, 165, 0)

class Vector2:
    
    
    def __init__(self, x: float = 0, y: float = 0):
        self.x = x
        self.y = y
    
    def __add__(self, other):
        return Vector2(self.x + other.x, self.y + other.y)
    
    def __mul__(self, scalar):
        return Vector2(self.x * scalar, self.y * scalar)
    
    def magnitude(self):
        return math.sqrt(self.x ** 2 + self.y ** 2)
    
    def normalize(self):
        mag = self.magnitude()
        if mag > 0:
            return Vector2(self.x / mag, self.y / mag)
        return Vector2(0, 0)
    
    def rotate(self, angle):
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        return Vector2(
            self.x * cos_a - self.y * sin_a,
            self.x * sin_a + self.y * cos_a
        )


class Road:
    
    
    def __init__(self, game):
        self.game = game
        self.road_segments = []
        self.intersections = []
        self.collision_mask = None
        self.create_road_network()
    
    def create_road_network(self):
        
        self.add_road_segment(50, 300, 1230, 300, 80) 
        self.add_road_segment(50, 558, 1230, 558, 80) 
       
        self.add_road_segment(90, 260, 90, 598, 80)    
        self.add_road_segment(1190, 260, 1190, 598, 80) 
        
        self.create_collision_mask()

    def add_road_segment(self, x1, y1, x2, y2, width):
        """Add a road segment."""
        self.road_segments.append({
            'start': (x1, y1),
            'end': (x2, y2),
            'width': width
        })
    
    def create_collision_mask(self):
        
        self.collision_mask = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.collision_mask.fill(BLACK)  
        
        for segment in self.road_segments:
            start = segment['start']
            end = segment['end']
            width = segment['width']
            pygame.draw.line(self.collision_mask, WHITE, start, end, width)
    
    def draw(self, surface):
       
        
        
        for segment in self.road_segments:
            start = segment['start']
            end = segment['end']
            width = segment['width']
            
            
            pygame.draw.line(surface, GRAY, start, end, width)
            
            pygame.draw.line(surface, DARK_GRAY, start, end, width + 4)
            pygame.draw.line(surface, GRAY, start, end, width)
            
       
            if width > 40:
                pygame.draw.line(surface, YELLOW, start, end, 2)
    
    def is_on_road(self, x, y):
        
        if (0 <= x < WINDOW_WIDTH and 0 <= y < WINDOW_HEIGHT):
            pixel_color = self.collision_mask.get_at((int(x), int(y)))
            return pixel_color[0] > 128 
        return False

class Sensor:
    
    def __init__(self, car, road, num_rays=8, max_distance=150):
        self.car = car
        self.road = road
        self.num_rays = num_rays
        self.max_distance = max_distance
        self.rays = []
        self.distances = []
    
    def cast_rays(self):
        
        self.rays = []
        self.distances = []
        
        for i in range(self.num_rays):
            
            angle_offset = (i - self.num_rays // 2) * (math.pi / (self.num_rays - 1))
            ray_angle = self.car.angle + angle_offset
            
            
            ray_dir = Vector2(math.cos(ray_angle), math.sin(ray_angle))
            
            
            collision_point, distance = self.cast_single_ray(ray_dir)
            
            self.rays.append({
                'start': (self.car.position.x, self.car.position.y),
                'end': collision_point,
                'distance': distance
            })
            self.distances.append(distance / self.max_distance)  # Normalize
    
    def cast_single_ray(self, direction):
        
        start_x, start_y = self.car.position.x, self.car.position.y
        
        for distance in range(1, self.max_distance + 1, 2):
            
            x = start_x + direction.x * distance
            y = start_y + direction.y * distance
            
           
            if (x < 0 or x >= WINDOW_WIDTH or 
                y < 0 or y >= WINDOW_HEIGHT or 
                not self.road.is_on_road(x, y)):
                return (x, y), distance
        
       
        end_x = start_x + direction.x * self.max_distance
        end_y = start_y + direction.y * self.max_distance
        return (end_x, end_y), self.max_distance
    
    def draw(self, surface):
        
        for ray in self.rays:
            color = RED if ray['distance'] < 50 else BLUE
            pygame.draw.line(surface, color, ray['start'], ray['end'], 1)
            pygame.draw.circle(surface, color, ray['end'], 3)

class NeuralNetwork:
    
    
    def __init__(self, input_size=8, hidden_size=12, output_size=2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        self.weights_input_hidden = np.random.randn(input_size, hidden_size) * 0.5
        self.weights_hidden_output = np.random.randn(hidden_size, output_size) * 0.5
        self.bias_hidden = np.random.randn(hidden_size) * 0.5
        self.bias_output = np.random.randn(output_size) * 0.5
        
        self.input_activations = np.zeros(input_size)
        self.hidden_activations = np.zeros(hidden_size)
        self.output_activations = np.zeros(output_size)
    
    def sigmoid(self, x):
        
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def tanh(self, x):
        
        return np.tanh(x)
    
    def forward(self, inputs):
       
        self.input_activations = np.array(inputs)
        
        
        hidden_input = np.dot(self.input_activations, self.weights_input_hidden) + self.bias_hidden
        self.hidden_activations = self.sigmoid(hidden_input)
        
        
        output_input = np.dot(self.hidden_activations, self.weights_hidden_output) + self.bias_output
        self.output_activations = self.tanh(output_input)
        
        return self.output_activations
    
    def mutate(self, mutation_rate=0.1, mutation_strength=0.2):
        
        if random.random() < mutation_rate:
            self.weights_input_hidden += np.random.randn(*self.weights_input_hidden.shape) * mutation_strength
        if random.random() < mutation_rate:
            self.weights_hidden_output += np.random.randn(*self.weights_hidden_output.shape) * mutation_strength
        if random.random() < mutation_rate:
            self.bias_hidden += np.random.randn(*self.bias_hidden.shape) * mutation_strength
        if random.random() < mutation_rate:
            self.bias_output += np.random.randn(*self.bias_output.shape) * mutation_strength
    
    def copy(self):
        
        new_net = NeuralNetwork(self.input_size, self.hidden_size, self.output_size)
        new_net.weights_input_hidden = self.weights_input_hidden.copy()
        new_net.weights_hidden_output = self.weights_hidden_output.copy()
        new_net.bias_hidden = self.bias_hidden.copy()
        new_net.bias_output = self.bias_output.copy()
        return new_net

class Car:
    
    
    def __init__(self, x, y, road, game=None):
        self.position = Vector2(x, y + 100)
        self.velocity = Vector2(0, 0)
        self.angle = 0
        self.angular_velocity = 0
        self.road = road
        self.game = game 
        
        
        self.width = 20
        self.height = 12
        self.max_speed = 5
        self.acceleration = 0.2
        self.friction = 0.95
        self.turn_speed = 0.05
        
        
        self.brain = NeuralNetwork()
        self.sensor = Sensor(self, road)
        self.fitness = 0
        self.alive = True
        self.time_alive = 0
        self.distance_traveled = 0
        self.last_position = Vector2(x, y)
        
        
        self.throttle = 0
        self.steering = 0
        self.is_ai_controlled = True
    
    def update_ai(self):
        
        if not self.alive:
            return
        
       
        self.sensor.cast_rays()
        
        
        inputs = self.sensor.distances
        outputs = self.brain.forward(inputs)
        
        self.steering = outputs[0]  
        self.throttle = outputs[1]  
        
        self.update_physics()
        self.update_fitness()
    
    def update_physics(self):
       
        old_position = Vector2(self.position.x, self.position.y)
        
        
        thrust = Vector2(math.cos(self.angle), math.sin(self.angle)) * self.throttle * self.acceleration
        self.velocity = self.velocity + thrust
        
        
        if self.velocity.magnitude() > 0.1:
            self.angle += self.steering * self.turn_speed * self.velocity.magnitude()
        
        self.velocity = self.velocity * self.friction
        
        if self.velocity.magnitude() > self.max_speed:
            self.velocity = self.velocity.normalize() * self.max_speed
        
        self.position = self.position + self.velocity
        
        if self.alive:
            distance_this_frame = (self.position + (old_position * -1)).magnitude()
            self.distance_traveled += distance_this_frame
        
        self.check_collisions()
        
        self.time_alive += 1
    
    def check_collisions(self):
        
        if (self.position.x < 0 or self.position.x > WINDOW_WIDTH or
            self.position.y < 0 or self.position.y > WINDOW_HEIGHT):
            self.alive = False
            return
        
        
        if not self.road.is_on_road(self.position.x, self.position.y):
            self.alive = False
            return
    
    def update_fitness(self):
        
        
        distance_bonus = self.distance_traveled * 2  
        survival_bonus = self.time_alive * 0.1       
        speed_bonus = self.velocity.magnitude() * 5   
        
        self.fitness = distance_bonus + survival_bonus + speed_bonus
        
       
        forward_dir = Vector2(math.cos(self.angle), math.sin(self.angle))
        if self.velocity.magnitude() > 0:
            dot_product = (self.velocity.x * forward_dir.x + self.velocity.y * forward_dir.y)
            if dot_product < 0:
                self.fitness -= abs(dot_product) * 10
    
    def reset(self, x, y):
        
        self.position = Vector2(x, y)
        self.velocity = Vector2(0, 0)
        self.angle = 0
        self.fitness = 0
        self.alive = True
        self.time_alive = 0
        self.distance_traveled = 0
        self.last_position = Vector2(x, y)
    
    def draw(self, surface):
       
        if not self.alive:
            return
        
        if hasattr(self, 'game') and hasattr(self.game, 'car_image') and self.game.car_image:
            
            rotated_image = pygame.transform.rotate(self.game.car_image, -self.angle * 180/math.pi)
            
            rect = rotated_image.get_rect(center=(self.position.x, self.position.y))
            surface.blit(rotated_image, rect.topleft)
            
            
            front_x = self.position.x + math.cos(self.angle) * self.width/2
            front_y = self.position.y + math.sin(self.angle) * self.width/2
            pygame.draw.circle(surface, WHITE, (int(front_x), int(front_y)), 3)
        else:
            
            cos_a = math.cos(self.angle)
            sin_a = math.sin(self.angle)
            
            
            corners = [
                (-self.width/2, -self.height/2),
                (self.width/2, -self.height/2),
                (self.width/2, self.height/2),
                (-self.width/2, self.height/2)
            ]
            
            
            rotated_corners = []
            for corner in corners:
                rotated_x = corner[0] * cos_a - corner[1] * sin_a + self.position.x
                rotated_y = corner[0] * sin_a + corner[1] * cos_a + self.position.y
                rotated_corners.append((rotated_x, rotated_y))
            
            
            color = BLUE
            pygame.draw.polygon(surface, color, rotated_corners)
            
           
            front_x = self.position.x + cos_a * self.width/2
            front_y = self.position.y + sin_a * self.width/2
            pygame.draw.circle(surface, WHITE, (int(front_x), int(front_y)), 3)

class NetworkVisualizer:
    
    
    def __init__(self, x, y, width, height):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    
    def draw(self, surface, network):
       
        if not hasattr(network, 'input_activations'):
            return
        
       
        pygame.draw.rect(surface, (0, 0, 0, 128), (self.x, self.y, self.width, self.height))
        pygame.draw.rect(surface, WHITE, (self.x, self.y, self.width, self.height), 2)
        
        
        input_x = self.x + 30
        hidden_x = self.x + self.width // 2
        output_x = self.x + self.width - 30
        
        input_count = len(network.input_activations)
        hidden_count = len(network.hidden_activations)
        output_count = len(network.output_activations)
        
        
        self.draw_connections(surface, network, input_x, hidden_x, output_x, 
                            input_count, hidden_count, output_count)
        
        
        self.draw_layer(surface, network.input_activations, input_x, "Input")
        self.draw_layer(surface, network.hidden_activations, hidden_x, "Hidden")
        self.draw_layer(surface, network.output_activations, output_x, "Output")
        
        
        font = pygame.font.Font(None, 24)
        title = font.render("Neural Network", True, WHITE)
        surface.blit(title, (self.x + 10, self.y + 5))
    
    def draw_connections(self, surface, network, input_x, hidden_x, output_x, 
                        input_count, hidden_count, output_count):
        
        
        for i in range(input_count):
            input_y = self.y + 40 + (i + 1) * (self.height - 80) // (input_count + 1)
            for j in range(hidden_count):
                hidden_y = self.y + 40 + (j + 1) * (self.height - 80) // (hidden_count + 1)
                weight = network.weights_input_hidden[i][j]
                color = (255, 0, 0) if weight > 0 else (0, 0, 255)
                alpha = min(255, abs(weight) * 100)
                if alpha > 10:
                    pygame.draw.line(surface, (*color, alpha), 
                                   (input_x, input_y), (hidden_x, hidden_y), 1)
        
        
        for i in range(hidden_count):
            hidden_y = self.y + 40 + (i + 1) * (self.height - 80) // (hidden_count + 1)
            for j in range(output_count):
                output_y = self.y + 40 + (j + 1) * (self.height - 80) // (output_count + 1)
                weight = network.weights_hidden_output[i][j]
                color = (255, 0, 0) if weight > 0 else (0, 0, 255)
                alpha = min(255, abs(weight) * 100)
                if alpha > 10:
                    pygame.draw.line(surface, (*color, alpha), 
                                   (hidden_x, hidden_y), (output_x, output_y), 1)
    
    def draw_layer(self, surface, activations, x, layer_name):
        
        count = len(activations)
        for i, activation in enumerate(activations):
            y = self.y + 40 + (i + 1) * (self.height - 80) // (count + 1)
            
            
            intensity = max(0, min(255, abs(activation) * 255))
            color = (intensity, intensity, intensity)
            
            pygame.draw.circle(surface, color, (x, y), 8)
            pygame.draw.circle(surface, WHITE, (x, y), 8, 2)
            
            
            font = pygame.font.Font(None, 16)
            text = font.render(f"{activation:.2f}", True, WHITE)
            surface.blit(text, (x + 12, y - 8))

class GeneticAlgorithm:
    
    
    def __init__(self, population_size=50):
        self.population_size = population_size
        self.generation = 0
        self.best_fitness = 0
    
    def create_new_generation(self, cars):
        
        cars.sort(key=lambda car: car.fitness, reverse=True)
        
        
        if cars[0].fitness > self.best_fitness:
            self.best_fitness = cars[0].fitness
        
        new_cars = []
        
        
        elite_count = max(1, self.population_size // 5)
        for i in range(elite_count):
            new_car = Car(150, 200, cars[0].road, cars[0].game)  
            new_car.brain = cars[i].brain.copy()
            new_car.is_ai_controlled = True
            new_cars.append(new_car)
        
        
        while len(new_cars) < self.population_size:
            parent = random.choice(cars[:elite_count * 2])
            new_car = Car(150, 200, parent.road, parent.game)  
            new_car.brain = parent.brain.copy()
            new_car.brain.mutate()
            new_car.is_ai_controlled = True
            new_cars.append(new_car)
        
        self.generation += 1
        return new_cars

class Game:
    
    
    def __init__(self):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Self-Driving Evolution Simulator")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.small_font = pygame.font.Font(None, 24)
        
        
        try:
            self.car_image = pygame.image.load("car_blue.png").convert_alpha()
            self.car_image = pygame.transform.scale(self.car_image, (30, 16))  
        except:
            print("Error: Could not load car_blue.png. Using rectangle representation instead.")
            self.car_image = None
            
        try:
            self.grass_texture = pygame.image.load("grass_texture.png").convert()
            
            if (self.grass_texture.get_width() < WINDOW_WIDTH or 
                self.grass_texture.get_height() < WINDOW_HEIGHT):
                self.grass_texture = pygame.transform.scale(self.grass_texture, (WINDOW_WIDTH, WINDOW_HEIGHT))
            
            self.grass_background = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT))
            for x in range(0, WINDOW_WIDTH, self.grass_texture.get_width()):
                for y in range(0, WINDOW_HEIGHT, self.grass_texture.get_height()):
                    self.grass_background.blit(self.grass_texture, (x, y))
        except:
            print("Error: Could not load grass_texture.png. Using solid green color instead.")
            self.grass_background = None
        
        
        self.road = Road(self)
        self.ai_cars = []
        self.genetic_algorithm = GeneticAlgorithm(30)
        self.network_visualizer = NetworkVisualizer(20, 20, 300, 200)  
        
        
        self.show_sensors = True
        self.running = True
        
        self.create_ai_population()
    
    def create_ai_population(self):
        
        self.ai_cars = []
        for _ in range(self.genetic_algorithm.population_size):
            car = Car(150, 200, self.road, game=self)  
            car.is_ai_controlled = True
            self.ai_cars.append(car)
    
    def draw_background(self, surface):
        if self.grass_background:
            surface.blit(self.grass_background, (0, 0))
        else:
            
            surface.fill(GREEN)

    def handle_events(self):
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    self.reset_simulation()
                elif event.key == pygame.K_s:
                    self.show_sensors = not self.show_sensors
                elif event.key == pygame.K_n:
                    self.next_generation()
    
    def reset_simulation(self):
        
        self.genetic_algorithm.generation = 0
        self.genetic_algorithm.best_fitness = 0
        self.create_ai_population()
    
    def next_generation(self):
        
        alive_cars = [car for car in self.ai_cars if car.fitness > 0]
        if len(alive_cars) < 5:
            alive_cars = self.ai_cars  
        
        self.ai_cars = self.genetic_algorithm.create_new_generation(alive_cars)
    
    def update(self):
        
        
        alive_count = 0
        for car in self.ai_cars:
            if car.alive:
                car.update_ai()
                alive_count += 1
        
        
        if alive_count == 0 or (self.ai_cars and self.ai_cars[0].time_alive > 2000):
            self.next_generation()
    
    def draw(self):
        
        
        self.draw_background(self.screen)
        
        
        self.road.draw(self.screen)
        
        
        for car in self.ai_cars:
            car.draw(self.screen)
            if self.show_sensors and car.alive:
                car.sensor.draw(self.screen)
        
        
        best_car = max(self.ai_cars, key=lambda c: c.fitness)
        if best_car.alive:
            self.network_visualizer.draw(self.screen, best_car.brain)
        
        
        self.draw_ui()
        
        pygame.display.flip()
    
    def draw_ui(self):
        
        
        controls = [
            "R: Reset",
            "S: Toggle Sensors",
            "N: Next Generation"
        ]
        
        
        for i, control in enumerate(controls):
            text = self.small_font.render(control, True, WHITE)
            self.screen.blit(text, (WINDOW_WIDTH - 150, 50 + i * 25))
        
        
        alive_count = sum(1 for car in self.ai_cars if car.alive)
        best_car = max(self.ai_cars, key=lambda c: c.fitness)
        
        stats = [
            f"Generation: {self.genetic_algorithm.generation}",
            f"Cars Alive: {alive_count}/{len(self.ai_cars)}",
            f"Best Distance: {best_car.distance_traveled:.1f}",
            f"Best Fitness: {best_car.fitness:.1f}",
            f"All-Time Best: {self.genetic_algorithm.best_fitness:.1f}"
        ]
        
        
        for i, stat in enumerate(stats):
            text = self.small_font.render(stat, True, WHITE)
            self.screen.blit(text, (WINDOW_WIDTH - 200, 150 + i * 25))
    
    def run(self):
        
        while self.running:
            self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)
        
        pygame.quit()

if __name__ == "__main__":
    game = Game()
    game.run()